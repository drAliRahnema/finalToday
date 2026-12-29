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

    The prefix quota is non-increasing with depth. Integer steps can be zero.
    The schedule applies to per-head masks; a fixed token budget projects their
    votes onto one layer mask, breaking ties by head-max pooled score.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register
from .snapkv import observation_window_attention

@register("pyramidkv")
class PyramidKV(EvictionMethod):
    description = (
        "PyramidKV adaptation: SnapKV scores, non-increasing per-head quotas "
        "with depth, then head votes at a fixed token budget."
    )
    source = "Cai et al. 2025, ICLR -- github.com/zefan-cai/pyramidkv"

    def __init__(self, pool_kernel: int = 5, pooling: str = "avg", beta: float = 20.0):
        # official defaults: kernel_size=5, pooling='avgpool', beta=20
        if pooling not in ("avg", "max"):
            raise ValueError(f"pooling must be 'avg' or 'max', got {pooling!r}")
        self.pool_kernel = pool_kernel
        self.pooling = pooling
        self.beta = beta

    def _layer_capacity(self, ctx: LayerContext, w: int) -> int:
        """Compute the per-head prefix quota; a single layer gets the base span."""
        span = max(ctx.capacity - w, 0)
        if ctx.num_layers <= 1:
            return span
        beta = max(1, int(self.beta))
        min_num = span // beta                            # official: // beta
        max_num = span * 2 - min_num                      # official: *2 - min_num
        n_layers = max(int(ctx.num_layers), 2)
        if max_num >= ctx.seq_len - w:                    # official clamp
            max_num = ctx.seq_len - w
            min_num = span * 2 - max_num
        steps = (max_num - min_num) // (n_layers - 1)     # official divisor
        depth = min(max(0, int(ctx.layer_idx)), n_layers - 1)
        return int(max_num - depth * steps)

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
        votes = per_head.sum(axis=0)
        order = np.lexsort((np.arange(s), -head_max, -votes, ~window_mask))
        keep_mask = np.zeros(s, dtype=bool)
        keep_mask[order[:ctx.capacity]] = True
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=head_max,
            info={"layer_prefix_budget": layer_budget - w, "beta": self.beta,
                  "pooling": self.pooling, "window": w,
                  "num_layers": max(int(ctx.num_layers), 1)},
        )
