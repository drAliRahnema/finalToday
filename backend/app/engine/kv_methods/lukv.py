"""LU-KV -- long-horizon head-wise KV budget allocation.

Tang et al., "Predicting Future Utility: Global Combinatorial Optimization for
Task-Agnostic KV Cache Eviction", ICML 2026.
https://github.com/baidu-baige/LU-KV (kvpress fork; kvpress/presses/LU_press.py,
clone verified 2026-10-31 @ commit 1c6c3fd)

OFFICIAL ALGORITHM (LUPress):
  LU-KV is a METRIC-AGNOSTIC ALLOCATION layer wrapped around a token scorer
  (SnapKV / KeyDiff / EA).  Offline, future full-attention decoding profiles a
  loss-versus-budget curve per (head); a convex-hull relaxation + marginal-
  utility greedy solver turns it into a static per-head KEEP-RATE table.
  Online (LUPress.compress):
    1. inner press scores tokens per head (b, H, S);
    2. sink (4) and recent window (32) are force-kept by setting their scores
       to the max score;
    3. per-head keep rate -> ideal counts = rate * seq_len, integerised with
       floor + remainder to the largest fractional parts, clamped >= 1;
    4. each head keeps the top-count tokens under ITS OWN scores -> head-wise
       NON-UNIFORM budgets at a constant global compression ratio.

HARNESS ADAPTATION: use normalized SnapKV scores on unprotected positions
instead of offline marginal utilities. Each protected slot costs one unit
per head; only the remaining units participate in the pooled allocation.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register
from .snapkv import observation_window_attention

@register("lukv")
class LUKV(EvictionMethod):
    description = (
        "LU-KV proxy: global top-k over normalized per-head SnapKV scores "
        "instead of offline loss curves; protect sink and recent tokens."
    )
    source = ("Tang et al. 2026, ICML -- github.com/baidu-baige/LU-KV "
              "(kvpress LU_press; online concave solver, see docstring)")

    def __init__(self, pool_kernel: int = 5):
        # official default inner press = SnapKV (avg-pool kernel 5 core)
        self.pool_kernel = pool_kernel

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        h = ctx.num_heads
        scores, w = observation_window_attention(ctx, self.pool_kernel, "avg")
        protect = ctx.protected(w)
        rowmax = scores.max(axis=1, keepdims=True)
        scores_tok = np.where(protect, rowmax + 1.0, scores).max(axis=0)
        free = scores[:, ~protect]
        norm = free / np.maximum(free.sum(axis=1, keepdims=True), 1e-12)
        pool = h * (ctx.capacity - int(protect.sum()))
        per_head = np.tile(protect, (h, 1))
        per_head[:, ~protect] = self._topk_mask(norm.ravel(), pool).reshape(norm.shape)
        keep_mask = self._project_heads(ctx, per_head, scores_tok, protect)

        head_kept = per_head.sum(axis=1)
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=scores_tok,
            info={"pool_budget": int(pool), "window": int(w),
                  "head_budget_min": int(head_kept.min()),
                  "head_budget_max": int(head_kept.max()),
                  "head_budget_cv": round(float(head_kept.std() /
                                               max(head_kept.mean(), 1e-9)), 3)},
        )
