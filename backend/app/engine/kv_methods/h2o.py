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
    (an inclusive diagonal band can include the current position as well).

HARNESS ADAPTATION: this harness has a fixed token ``budget`` rather than
ratio-of-sequence caches, so we set ``recent = int(recent_ratio * seq_len)``
(official formula, clamped to the budget) and give the heavy-hitter quota the
rest.  Selection is done per head and exposed
via ``per_head_keep_mask``. Overlap with the last R positions can leave
vacancies; the token mask fills them by total received attention. R here is
a count, not the R+1 positions of an inclusive diagonal band.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("h2o")
class H2O(EvictionMethod):
    description = (
        "H2O adaptation: per-head cumulative received-attention top-k "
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
        recent_budget = min(max(0, int(self.recent_ratio * s)), ctx.capacity)
        heavy_budget = ctx.capacity - recent_budget

        recent_mask = self._sink_and_recent_mask(s, sink=0, recent=recent_budget)

        # per-head accumulated attention received (official sum over queries)
        received_h = ctx.attn.sum(axis=1, dtype=np.float64)
        per_head = np.zeros((ctx.num_heads, s), dtype=bool)
        for h in range(ctx.num_heads):
            # official topk over the FULL accumulated score (recent included)
            heavy = self._topk_mask(received_h[h], heavy_budget)
            per_head[h] = heavy | recent_mask
        if ctx.capacity == s:
            per_head.fill(True)

        received = received_h.sum(axis=0)
        keep_mask = self._project_heads(ctx, per_head, received, recent_mask)
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=received,
            info={"recent_budget": recent_budget, "heavy_budget": heavy_budget},
        )
