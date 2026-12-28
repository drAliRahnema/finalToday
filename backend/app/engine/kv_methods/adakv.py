"""AdaKV (Ada-SnapKV).

Feng et al., "Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget
Allocation for Efficient LLM Inference", NeurIPS 2025.
https://github.com/FFY0/AdaKV

OFFICIAL ALGORITHM (adaptive_snapkv/monkeypatch/snapkv_utils.py,
AdaptiveSnapKV.update_kv + calcul_attn_sore):
  1. Scoring differs from SnapKV: observation-window attention with
     ``window_size=32``, averaged (MEAN, not sum) over the window queries,
     then ``F.max_pool1d`` with ``kernel_size=7`` (official class defaults:
     window_size=32, kernel_size=7, pooling='maxpool').
  2. ADAPTIVE BUDGET across heads: for the layer, sort each head's scores
     descending; flatten the per-head sorted score vectors and take a GLOBAL
     top-k of size ``num_heads * base_capacity``.  The number of entries each
     head contributes becomes that head's quota ``c_h`` (heads whose attention
     is concentrated naturally contribute more of the global top-k).
  3. Floor smoothing: ``capacity_h = round(c_h * (1 - floor_ratio) +
     floor_capacity)`` with ``floor_capacity = int(base_capacity *
     floor_ratio)``, keeping the total at ~``num_heads * base_capacity``
     (up to per-head rounding).  Official optional flags ``normalize``
     (per-head top-capacity mass reweighting) and ``skip`` (uniform-budget
     warm-up layers) default to off / 0 and are not modelled here.
  4. Each head keeps its own top-``capacity_h`` prefix tokens plus the window.
     (pyram_mode additionally gives ``base_capacity`` the same depth-growing
     schedule as PyramidKV.)

HARNESS ADAPTATION: ``base_capacity = ctx.budget - window`` (the token quota
is shared across heads here), so ``sum_h capacity_h == num_heads *
base_capacity`` exactly as official.  Per-head selections are exposed via
``per_head_keep_mask``; the token-level mask keeps the window plus tokens
ranked by (number of heads that selected it, head-max score) trimmed to
``ctx.budget`` votes.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register
from .snapkv import _pool_1d

@register("adakv")
class AdaKV(EvictionMethod):
    description = (
        "Official Ada-KV: SnapKV-style window scores (mean over queries, "
        "max-pool kernel 7) with a GLOBAL top-k across all heads deciding "
        "each head's budget (floor-smoothed), so concentrated heads keep "
        "more and dispersed heads fewer tokens than a uniform split."
    )
    source = "Feng et al. 2025, NeurIPS -- github.com/FFY0/AdaKV"

    def __init__(self, pool_kernel: int = 7, pooling: str = "max",
                 floor_ratio: float = 0.25, window: int = 32):
        # official AdaptiveSnapKV defaults: kernel 7, maxpool, window 32
        if pooling not in ("avg", "max"):
            raise ValueError(f"pooling must be 'avg' or 'max', got {pooling!r}")
        self.pool_kernel = pool_kernel
        self.pooling = pooling
        self.floor_ratio = floor_ratio
        self.window = window

    def _head_scores(self, ctx: LayerContext) -> tuple[np.ndarray, int]:
        """Official calcul_attn_sore: window attention, MEAN over queries,
        pooled (kernel 7, max by default).  Returns (H, S) with window = 0."""
        w = min(self.window, ctx.observation_window, ctx.seq_len)
        s = ctx.seq_len
        prefix = ctx.attn[:, s - w:, : s - w].mean(axis=1).astype(np.float64)
        scores = np.zeros((ctx.num_heads, s), dtype=np.float64)
        scores[:, : s - w] = np.stack([_pool_1d(prefix[h], self.pool_kernel, self.pooling)
                                       for h in range(ctx.num_heads)])
        return scores, w

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores, w = self._head_scores(ctx)
        s = ctx.seq_len
        window_mask = np.zeros(s, dtype=bool)
        window_mask[s - w:] = True
        base_capacity = max(ctx.budget - w, 0)
        h = ctx.num_heads

        # ---- official adaptive budget: global top-k over per-head SORTED scores
        capacity = np.full(h, base_capacity, dtype=np.int64)
        if base_capacity > 0:
            sorted_scores = np.sort(scores[:, : s - w], axis=1)[:, ::-1]
            flat = sorted_scores.reshape(-1)                      # (H*(S-w),)
            k = h * base_capacity
            if k < flat.size:
                thresh_idx = np.argpartition(-flat, k - 1)[:k]
            else:
                thresh_idx = np.arange(flat.size)
            counts = np.bincount(thresh_idx // max(s - w, 1), minlength=h)[:h]
            floor_capacity = int(base_capacity * self.floor_ratio)
            capacity = np.rint(counts * (1.0 - self.floor_ratio) + floor_capacity).astype(np.int64)
            capacity = np.clip(capacity, 0, max(s - w, 0))

        # ---- per-head selection (official gather of top-capacity_h indices)
        per_head = np.tile(window_mask, (h, 1))
        if base_capacity > 0:
            s_pref = scores.copy()
            s_pref[:, s - w:] = -np.inf
            order = np.argsort(-s_pref[:, : s - w], axis=1)       # (H, S-w) token idx
            ranks = np.arange(s - w)[None, :]
            sel = ranks < capacity[:, None]                       # per head top-c_h
            rows = np.repeat(np.arange(h), [int(c) for c in capacity])
            per_head[rows, order[sel]] = True

        # ---- token-level reduction: votes, then head-max score tiebreak
        votes = per_head.sum(axis=0).astype(np.float64)
        head_max = scores.max(axis=0)
        token_scores = votes * 1e6 + head_max
        token_scores[window_mask] = np.inf
        keep_mask = self._topk_mask(token_scores, ctx.budget)
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={"base_capacity": base_capacity,
                  "head_capacity": capacity.tolist(),
                  "pooling": self.pooling, "pool_kernel": self.pool_kernel,
                  "window": w},
        )
