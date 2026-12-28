"""KVzip.

Kim et al., "KVzip: Query-Agnostic KV Cache Compression with Context
Reconstruction", NeurIPS 2025 (Oral). https://github.com/snu-mllab/KVzip

OFFICIAL ALGORITHM (attention/score.py::KVScore):
  * An auxiliary "repeat the context" forward pass generates queries whose
    attention patterns reveal which KV pairs are needed to RECONSTRUCT the
    context (query-agnostic: no downstream question involved).
  * Per layer / KV head the importance of a cached key is
        score = softmax(QK^T/sqrt(d))[..., ctx].amax(dim=(-3, -2))
    i.e. the MAX over the GQA group and over the query axis -- NOT the sum
    (a token matters if ANY query needs it strongly).
  * Selection is a GLOBAL threshold over the stacked per-layer scores
    (keep the top ``ratio`` fraction across ALL layers), with the first
    ``sink`` tokens always kept.

HARNESS ADAPTATION: we cannot run the repeat-task pass inside
``select_keep_mask`` (one causal forward of the real prompt is all the
harness captures), so the query axis is the prompt's own queries rather than
repeat-task queries.  The OFFICIAL aggregation (amax over heads and queries)
and the official always-keep-sink rule are implemented literally; the global
threshold becomes this layer's ``ctx.budget`` quota.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("kvzip")
class KVzip(EvictionMethod):
    description = (
        "Official KVzip aggregation: per-token importance = MAX (not sum) of "
        "received attention over heads and queries -- a token matters if any "
        "query leans on it strongly; sink prefix always kept. (Prompt queries "
        "stand in for the repeat-task queries the paper's auxiliary pass uses.)"
    )
    source = "Kim et al. 2025, NeurIPS Oral -- github.com/snu-mllab/KVzip"

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s = ctx.seq_len
        # official: amax over the query axis and the GQA group (heads here)
        scores = ctx.attn.max(axis=(0, 1)).astype(np.float64)   # (S,)
        sink_mask = self._sink_and_recent_mask(s, ctx.sink_tokens, 0)
        ranked = scores.copy()
        ranked[sink_mask] = np.inf
        keep_mask = self._topk_mask(ranked, ctx.budget)
        return SelectionResult(
            keep_mask=keep_mask,
            scores=scores,
            info={"aggregation": "amax(heads, queries)", "sink": int(sink_mask.sum())},
        )
