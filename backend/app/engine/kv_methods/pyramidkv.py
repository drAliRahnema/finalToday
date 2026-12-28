"""PyramidKV.

Cai et al., "PyramidKV: Dynamic KV Cache Compression based on Pyramids of
Information Entropy", ICLR 2025. https://github.com/zefan-cai/pyramidkv

OFFICIAL ALGORITHM (pyramidkv/pyramidkv_utils.py, PyramidKVCluster.update_kv):
  Scoring is SnapKV's (observation window -> sum over window queries ->
  avg/max-pool kernel 5), but the PER-LAYER budget follows a pyramid schedule
  computed from two constants (official defaults, e.g. Llama-31-8B:
  max_capacity_prompt=2048, window_size=64, beta=20):

      min_num = (max_capacity_prompt - window) // beta
      max_num = (max_capacity_prompt - window) * 2 - min_num
      steps   = (max_num - min_num) // (num_hidden_layers - 1)
      layer_prefix_budget(l) = max_num - l * steps

  i.e. BUDGET GROWS WITH DEPTH: the early layers keep the fewest prefix
  tokens, deeper layers keep up to ~2x the average -- the opposite of the
  naive centred interpolation, because the paper argues early layers must
  attend locally while information concentrates in deeper layers.

HARNESS ADAPTATION: ``ctx.budget - window`` plays the role of the official
``max_capacity_prompt - window_size`` span, whose schedule mean equals the
span up to the ``// beta`` floor, so the per-layer mean matches the harness
budget.  The schedule arithmetic itself (floor divisions, divisor
``num_hidden_layers - 1``, official clamp formulas) is EXACT -- verified by
``tests/test_official_parity.py`` against the official cluster at commit
68cd9551.  Scoring and per-head selection are shared with SnapKV via
``observation_window_attention``.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register
from .snapkv import _max_pool_1d, observation_window_attention

@register("pyramidkv")
class PyramidKV(EvictionMethod):
    description = (
        "Official PyramidKV: SnapKV scoring with a per-layer budget schedule "
        "that GROWS linearly with depth (min_num at layer 0, ~2x average at "
        "the last layer, beta=20 official default)."
    )
    source = "Cai et al. 2025, ICLR -- github.com/IsaacRe/PyramidKV"

    def __init__(self, pool_kernel: int = 5, pooling: str = "avg", beta: float = 20.0):
        # official defaults: kernel_size=5, pooling='avgpool', beta=20
        if pooling not in ("avg", "max"):
            raise ValueError(f"pooling must be 'avg' or 'max', got {pooling!r}")
        self.pool_kernel = pool_kernel
        self.pooling = pooling
        self.beta = beta

    def _layer_capacity(self, ctx: LayerContext, w: int) -> int:
        """Official PyramidKVCluster budget schedule, EXACT official arithmetic
        (pyramidkv_utils.py @ 68cd9551, verified 25 Nov round-6 by
        ``tests/test_official_parity.py``): floor divisions, divisor
        ``num_hidden_layers - 1`` and the official clamp formulas verbatim.
        Harness mapping: ``ctx.budget - w`` plays the role of the official
        ``max_capacity_prompt - window_size`` span (the schedule's mean prefix
        budget equals this span up to the ``// beta`` floor)."""
        span = max(int(ctx.budget) - int(w), 0)           # = max_capacity_prompt - window
        beta = int(self.beta)
        min_num = span // beta                            # official: // beta
        max_num = span * 2 - min_num                      # official: *2 - min_num
        n_layers = max(int(ctx.num_layers), 2)
        if max_num >= ctx.seq_len - w:                    # official clamp
            max_num = ctx.seq_len - w
            min_num = span * 2 - max_num
        steps = (max_num - min_num) // (n_layers - 1)     # official divisor
        l = min(int(ctx.layer_idx), n_layers - 1)
        return int(max_num - l * steps)

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores, w = observation_window_attention(ctx, self.pool_kernel, self.pooling)
        s = ctx.seq_len
        layer_budget = self._layer_capacity(ctx, w) + w

        window_mask = np.zeros(s, dtype=bool)
        window_mask[s - w:] = True
        remaining = max(layer_budget - int(window_mask.sum()), 0)

        # official selection is per head over the prefix region
        per_head = np.tile(window_mask, (ctx.num_heads, 1))
        if remaining > 0:
            s_pref = scores.copy()
            s_pref[:, s - w:] = -np.inf
            for h in range(ctx.num_heads):
                per_head[h] |= self._topk_mask(s_pref[h], remaining)

        head_max = scores.max(axis=0)
        token_scores = head_max.copy()
        token_scores[window_mask] = np.inf
        if remaining > 0:
            cand = np.where(window_mask, np.inf, head_max)
            keep_mask = self._topk_mask(cand, ctx.budget)
        else:
            keep_mask = window_mask
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={"layer_prefix_budget": layer_budget - w, "beta": self.beta,
                  "pooling": self.pooling, "window": w,
                  "num_layers": max(int(ctx.num_layers), 1)},
        )
