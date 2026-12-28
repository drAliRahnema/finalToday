"""H2O -- Heavy-Hitter Oracle.

Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of
Large Language Models", NeurIPS 2023.
https://github.com/FMInference/H2O (h2o_hf/utils_lm_eval/modify_llama.py)

OFFICIAL ALGORITHM (LlamaAttention_heavy_hitter.forward, lines 130-165):
  1. ``heavy_budget = int(heavy_ratio * seq_len)``,
     ``recent_budget = int(recent_ratio * seq_len)`` -- official CLI defaults:
     ``--recent_ratio 0.1`` (and heavy_ratio such that heavy+recent is the
     desired cache fraction).  BOTH budgets scale with the CURRENT sequence
     length, not with a fixed cache size.
  2. Heavy-hitter score = attention each key position has RECEIVED, summed
     over the query axis, PER HEAD (``tmp_sum = softmax(attn).sum(dim=-2)``,
     shape (b, heads, keys)).  Note the official code does NOT exclude the
     recent band before the top-k: ``tmp_sum.topk(heavy_budget)`` is taken
     over the whole accumulated score.
  3. Final mask = heavy-hitter top-k  OR  recent band
     (``tril(diagonal=recent_budget) & triu(diagonal=-recent_budget)`` -- for
     the final query this is exactly the trailing ``recent_budget`` tokens).

HARNESS ADAPTATION: this harness has a fixed token ``budget`` rather than
ratio-of-sequence caches, so we set ``recent = int(recent_ratio * seq_len)``
(official formula, clamped to the budget) and give the heavy-hitter quota the
rest.  Selection is done per head exactly like the official code and exposed
via ``per_head_keep_mask``; the token-level mask is the head-union trimmed to
``budget`` by head-max received attention.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("h2o")
class H2O(EvictionMethod):
    description = (
        "Official H2O: per-head cumulative received-attention top-k "
        "(no recent exclusion, OR-joined) plus the trailing recency band; "
        "recent = int(0.1 * seq_len) per the official recent_ratio default."
    )
    source = "Zhang et al. 2023, NeurIPS -- github.com/FMInference/H2O"

    def __init__(self, recent_ratio: float = 0.1):
        # official run_lm_eval_harness.py default: --recent_ratio 0.1
        self.recent_ratio = recent_ratio

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s = ctx.seq_len
        # official: recent_budget = int(recent_ratio * seq_len)
        recent_budget = min(int(self.recent_ratio * s), ctx.budget, s)
        heavy_budget = max(ctx.budget - recent_budget, 0)

        recent_mask = self._sink_and_recent_mask(s, sink=0, recent=recent_budget)

        # per-head accumulated attention received (official sum over queries)
        received_h = ctx.attn.sum(axis=1)  # (heads, seq_len)
        per_head = np.zeros((ctx.num_heads, s), dtype=bool)
        for h in range(ctx.num_heads):
            # official topk over the FULL accumulated score (recent included)
            heavy = self._topk_mask(received_h[h].copy(), heavy_budget)
            per_head[h] = heavy | recent_mask

        # token-level reduction: union trimmed to budget by head-max received
        received = received_h.sum(axis=0)          # (seq_len,) aggregate score
        union = per_head.any(axis=0)
        if union.sum() > ctx.budget:
            cand = np.where(recent_mask, np.inf, received)
            keep_mask = self._topk_mask(cand, ctx.budget)
        else:
            keep_mask = union
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=received,
            info={"recent_budget": recent_budget, "heavy_budget": heavy_budget},
        )
