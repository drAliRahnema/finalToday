"""SpecAttn -- speculated top-p nucleus KV pruning.

Liu et al., "SpecAttn: Speculating Sparse Attention", arXiv:2510.27641 (2025).
Official code repos are empty/removed as of 2026-10-31 (LightConver/SpecAttn
deleted -- owner account gone; Concyclics/SpecAttn is an empty placeholder
repo), so this implementation follows the PAPER METHOD SECTION (Fig. 2
pipeline + Sec. 3, HTML of arXiv:2510.27641v1 read on 2026-10-31).  Like the
kivi/palu/duet precedent this carries the DOCUMENTED-IMPLEMENTATION label: the
one thing the paper needs that this harness does not have is a second (DRAFT)
MODEL, so the draft-attention source is an explicit approximation (below),
and the per-row nucleus here uses sorting rather than a specialized kernel.

OFFICIAL ALGORITHM:
  1. Layer mapping f: verifier layer j <- draft layer i chosen by
     argmax KL-similarity between attention distributions (DP over layers).
  2. During speculative decoding the draft model's attention rows are already
     computed; SPECULATE each verifier layer's important-token set as the
     top-p NUCLEUS of the mapped draft attention -- a sorting-free algorithm
     finds the minimal token set whose attention mass reaches p (error bound
     (1-p)*||V|| on the attention output).
  3. The verifier attends to / keeps ONLY the union of these speculated sets
     (dynamic KV pruning), giving >75% KV-access reduction.

HARNESS APPROXIMATION (single model, per-layer token budget):
  * draft surrogate: a SHALLOWER layer of the same model (li//2) supplies the
    speculative attention -- the paper's own KL-similarity alignment exists
    precisely because attention patterns transfer across depth; early layers
    stand in for the cheaper model.  kv_bridge passes it as
    ``ctx.aux['attn_draft']``; if absent (hand-built contexts) fall back to
    this layer's own rows, flagged in info.
  * nucleus per (draft head, query) row: minimal prefix reaching mass p via a
    stable descending sort, breaking ties by original token index.
  * token score: fraction of (head, query) nucleus sets that INCLUDE the
    token -- the speculated utility the verifier should keep it for.
  * keep = sink+recent protection (harness convention, mirrors the always-
    attended local window in the paper's decode loop) + top-budget by score.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("specattn")
class SpecAttn(EvictionMethod):
    description = (
        "SpecAttn (arXiv:2510.27641): keep tokens in the top-p nucleus of the "
        "speculated (draft) attention -- here the draft is a shallower layer of "
        "the same model (single-model harness approximation, see docstring); "
        "tokens scored by nucleus-membership frequency across heads/queries."
    )
    source = ("Liu et al. 2025, arXiv:2510.27641 -- SpecAttn (official repos "
              "empty/removed 2026-10-31; implemented from the paper's Sec. 3)")

    def __init__(self, top_p: float = 0.9):
        # paper's nucleus mass threshold; they grid p in (0.8, 0.95)
        self.top_p = float(min(max(top_p, 0.0), 1.0))

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        draft = ctx.aux.get("attn_draft") if ctx.aux else None
        if draft is not None and (draft.ndim != 3 or not draft.shape[0]
                      or draft.shape[-2:] != (ctx.seq_len, ctx.seq_len)):
            draft = None
        a = draft if draft is not None else ctx.attn
        s = ctx.seq_len
        p = self.top_p
        hits = np.zeros(s, dtype=np.int64)
        for head in a:
          order = np.argsort(-head, axis=1, kind="stable")
          weights = np.take_along_axis(head, order, axis=1)
          cum = np.cumsum(weights, axis=1, dtype=np.float64)
          # Compare mass BEFORE each key to p times the observed row mass.
          # This includes the crossing key but not its tied neighbours.
          take = weights > 0
          take[:, 0] &= p > 0
          take[:, 1:] &= cum[:, :-1] < p * cum[:, -1:]
          hits += np.bincount(order[take], minlength=s)
        scores = hits / (a.shape[0] * s)
        protect = ctx.protected(ctx.observation_window)
        cand = np.where(protect, np.inf, scores)
        keep_mask = self._topk_mask(cand, ctx.budget)

        return SelectionResult(
            keep_mask=keep_mask, scores=scores,
            info={"top_p": p,
                  "draft_source": "shallow-layer-attn" if draft is not None
                                  else "own-layer-fallback"},
        )
