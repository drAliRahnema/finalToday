"""SnapKV.

Li et al., "SnapKV: LLM Knows What You are Looking for Before Generation",
NeurIPS 2024. https://github.com/FasterDecoding/SnapKV

OFFICIAL ALGORITHM (snapkv/monkeypatch/snapkv_utils.py, SnapKV.update_kv):
  1. Recompute attention from ONLY the last `window_size` queries:
     ``attn = softmax(Q[..., -w:, :] K^T / sqrt(d))`` with a causal mask on
     the trailing w x w block (softmax in fp32).
  2. Sum each key column over the window-query axis, PER HEAD:
     ``attn_weights_sum = attn[:, :, -w:, :-w].sum(dim=-2)``  -> (H, S-w).
  3. Pool along the key axis with ``F.avg_pool1d`` (OFFICIAL DEFAULT) or
     ``F.max_pool1d``, ``kernel_size=5, padding=kernel//2, stride=1``.
  4. Per head take the top-k prefix positions; the trailing window is always
     kept verbatim.

OFFICIAL DEFAULTS: window_size=64, kernel_size=5, pooling='avgpool'.

HARNESS ADAPTATION: LayerContext exposes the true post-RoPE Q/K so steps 1-3
are reproduced literally; when only a zero proxy is available we fall back to
rows of the captured softmaxed ``ctx.attn`` (same window-query attention mass,
up to the renormalisation of the truncated rows).  The official method
selects per KV head; ``LayerContext`` is token-level, so we expose the
per-head selection through ``per_head_keep_mask`` and reduce the union to
exactly ``ctx.budget`` tokens using the head-max pooled score.
"""

from __future__ import annotations

import math

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

def _max_pool_1d(x: np.ndarray, kernel: int) -> np.ndarray:
    """1-D max pool, stride 1, same length. Padded slots are -inf (torch
    ``max_pool1d`` fills padding with the lowest representable value, so it
    never wins a max). Fixed in round 6 after the official-code parity test
    (``tests/test_official_parity.py``) caught an ``edge``-padding variant.
    Used by pyramidkv, adakv, rocketkv."""
    if x.shape[0] == 0:
        return x.astype(float)          # empty prefix: nothing to pool (pass10 item-52 crash)
    if kernel <= 1:
        return x
    pad = kernel // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="constant", constant_values=-np.inf)
    return np.max(np.lib.stride_tricks.sliding_window_view(xp, kernel)[: x.shape[0]], axis=1)

def _pool_1d(x: np.ndarray, kernel: int, mode: str = "avg") -> np.ndarray:
    """Mirror torch ``F.avg_pool1d``/``F.max_pool1d`` with padding=kernel//2,
    stride=1, odd kernel -> output length equals input length.

    * avg: zero padding INCLUDED in the denominator (torch default
      ``count_include_pad=True``) -- a plain box filter of width ``kernel``.
    * max: padded slots ignored (torch max_pool treats them as -inf).
    """
    if x.shape[0] == 0:
        return x.astype(float)
    if kernel <= 1:
        return x
    if mode == "max":
        return _max_pool_1d(x, kernel)
    pad = kernel // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="constant", constant_values=0.0)
    csum = np.concatenate(([0.0], np.cumsum(xp)))
    idx = np.arange(x.shape[0])
    return (csum[idx + kernel] - csum[idx]) / float(kernel)

def observation_window_attention(
    ctx: LayerContext, pool_kernel: int = 5, pooling: str = "avg"
) -> tuple[np.ndarray, int]:
    """Official SnapKV/PyramidKV/AdaKV scoring core.

    Returns ``(scores, w)`` where ``scores`` is (heads, seq_len): the pooled
    observation-window attention mass received by each PREFIX key column
    (window columns are 0), and ``w`` is the effective window size.
    """
    w = min(ctx.observation_window, ctx.seq_len)
    s = ctx.seq_len
    use_qk = ctx.queries is not None and ctx.keys is not None and bool(np.any(ctx.queries))
    if use_qk:
        d = max(int(ctx.head_dim), 1)
        q_w = ctx.queries[:, -w:, :].astype(np.float64)        # (H, w, d)
        logits = np.matmul(q_w, ctx.keys.astype(np.float64).transpose(0, 2, 1))
        logits /= math.sqrt(d)                                 # (H, w, S)
        tri = np.full((w, w), -np.inf)
        tri[np.tril_indices(w)] = 0.0                          # causal on w x w block
        logits[:, :, -w:] += tri
        mx = logits.max(axis=-1, keepdims=True)
        p = np.exp(logits - mx)                                # stable fp64 softmax
        p /= p.sum(axis=-1, keepdims=True)
        prefix_mass = p[:, :, : s - w].sum(axis=1)             # (H, S-w) sum over queries
    else:
        # proxy fallback: rows of the captured softmaxed attention (see docstring)
        prefix_mass = ctx.attn[:, -w:, : s - w].sum(axis=1).astype(np.float64)
    scores = np.zeros((ctx.num_heads, s), dtype=np.float64)
    pooled = np.stack([_pool_1d(prefix_mass[h], pool_kernel, pooling)
                       for h in range(ctx.num_heads)])
    scores[:, : s - w] = pooled
    return scores, w

@register("snapkv")
class SnapKV(EvictionMethod):
    description = (
        "Official SnapKV: per-head softmax(Q_window K^T/sqrt(d)) summed over "
        "the observation-window queries, avg-pooled (kernel 5, official "
        "default), per-head top-k over the prefix; the window is kept verbatim."
    )
    source = "Li et al. 2024, NeurIPS -- github.com/FasterDecoding/SnapKV"

    def __init__(self, pool_kernel: int = 5, pooling: str = "avg"):
        # official reset() defaults: kernel_size=5, pooling='avgpool'
        if pooling not in ("avg", "max"):
            raise ValueError(f"pooling must be 'avg' or 'max', got {pooling!r}")
        self.pool_kernel = pool_kernel
        self.pooling = pooling

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores, w = observation_window_attention(ctx, self.pool_kernel, self.pooling)
        s = ctx.seq_len
        window_mask = np.zeros(s, dtype=bool)
        window_mask[s - w:] = True                       # window always kept
        remaining = max(ctx.budget - int(window_mask.sum()), 0)

        # official selection is per head; expose it via per_head_keep_mask
        per_head = np.tile(window_mask, (ctx.num_heads, 1))
        if remaining > 0:
            s_pref = scores.copy()
            s_pref[:, s - w:] = -np.inf
            for h in range(ctx.num_heads):
                per_head[h] |= self._topk_mask(s_pref[h], remaining)

        # token-level reduction: head-max pooled score, trimmed to the budget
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
            info={"pooling": self.pooling, "pool_kernel": self.pool_kernel,
                  "window": w},
        )
