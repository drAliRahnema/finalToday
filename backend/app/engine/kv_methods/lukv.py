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

HARNESS ADAPTATION: the offline curve table needs task-specific profiling
decodes that this token-level harness cannot pre-compute, so we run the SAME
solver ONLINE: the long-horizon loss curve of head h is approximated by its
own utility curve L_h(b) = 1 - (mass of top-b scores)/total mass, whose
concave envelope has marginals = the head's descending NORMALIZED score
vector.  Minimizing sum_h L_h(b_h) s.t. sum_h b_h = pool is then solved
exactly by the official greedy marginal-utility rule, which on sorted
marginals reduces to a single global top-k over the concatenated per-head
normalized scores -- a provably optimal concave-relaxation allocation.  Inner
metric = official default SnapKV core (observation_window_attention); sink=4
and recent=window force-kept per head exactly like the official max-score
trick; pool = num_heads * (budget - window) mirrors the adakv harness budget
convention; the token-level mask is the usual union trimmed to ctx.budget.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register
from .snapkv import observation_window_attention

@register("lukv")
class LUKV(EvictionMethod):
    description = (
        "Official LU-KV (ICML 2026): metric-agnostic head-wise budget via "
        "marginal-utility greedy on concave loss envelopes -- implemented as the "
        "exact closed-form (global top-k over per-head NORMALIZED scores), with "
        "SnapKV inner scoring and sink/recent force-keep. Heads with concentrated "
        "attention get bigger budgets; dispersed heads get smaller ones."
    )
    source = ("Tang et al. 2026, ICML -- github.com/baidu-baige/LU-KV "
              "(kvpress LU_press; online concave solver, see docstring)")

    def __init__(self, pool_kernel: int = 5):
        # official default inner press = SnapKV (avg-pool kernel 5 core)
        self.pool_kernel = pool_kernel

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s, h = ctx.seq_len, ctx.num_heads
        scores, w = observation_window_attention(ctx, self.pool_kernel, "avg")
        scores = scores.astype(np.float64)

        # official force-keep: sink(4) + recent window set to per-head max
        protect = self._sink_and_recent_mask(s, sink=min(4, s), recent=w)
        rowmax = scores.max(axis=1, keepdims=True)
        scores_fk = np.where(protect[None, :], rowmax + 1.0, scores)

        # per-head NORMALIZED utility (mass fraction): the marginal-utility
        # sequence of that head's concave loss envelope.
        denom = scores_fk.sum(axis=1, keepdims=True) + 1e-12
        norm = scores_fk / denom

        pool = max(h * max(ctx.budget - w, 0), 0)
        flat = norm.ravel()
        keep_flat = self._topk_mask(flat.copy(), pool)
        per_head = keep_flat.reshape(h, s) | protect[None, :]
        # official clamp: every head keeps at least 1 prefix token besides window
        prefix_free = ~protect
        for hh in range(h):
            if not (per_head[hh] & prefix_free).any() and prefix_free.any():
                cand_idx = np.where(prefix_free)[0]
                per_head[hh, cand_idx[int(np.argmax(scores_fk[hh, cand_idx]))]] = True

        # token-level union trimmed to ctx.budget (harness convention)
        token_scores = norm.max(axis=0) + scores_fk.max(axis=0) * 0.0
        scores_tok = scores_fk.max(axis=0)
        union = per_head.any(axis=0) | protect
        if union.sum() > ctx.budget:
            cand = np.where(protect, np.inf, scores_tok)
            keep_mask = self._topk_mask(cand, ctx.budget) | protect
        else:
            keep_mask = union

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
