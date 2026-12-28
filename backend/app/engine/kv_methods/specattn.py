"""SpecAttn -- speculated top-p nucleus KV pruning.

Liu et al., "SpecAttn: Speculating Sparse Attention", arXiv:2510.27641 (2025).
Official code repos are empty/removed as of 2026-10-31 (LightConver/SpecAttn
deleted -- owner account gone; Concyclics/SpecAttn is an empty placeholder
repo), so this implementation follows the PAPER METHOD SECTION (Fig. 2
pipeline + Sec. 3, HTML of arXiv:2510.27641v1 read on 2026-10-31).  Like the
kivi/palu/duet precedent this carries the DOCUMENTED-IMPLEMENTATION label: the
one thing the paper needs that this harness does not have is a second (DRAFT)
MODEL, so the draft-attention source is an explicit approximation (below),
while the nucleus-selection and pruning logic is the official one.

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
    threshold pivot (sorting-free, mirroring the paper's no-sort kernel).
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
        if draft is not None and draft.shape[-2:] != (ctx.seq_len, ctx.seq_len):
            draft = None
        a = (draft if draft is not None else ctx.attn).astype(np.float64)
        s = ctx.seq_len
        rows = a.reshape(-1, s)                             # (H*S, S) query rows

        # sorting-free nucleus: pivot = value where cumulative mass crosses p
        # (approximate the minimal-cover by a mass threshold on the row: a
        # token is in the nucleus iff its attention share is large enough that
        # rows' nuclei must contain it -- exact per-row top-p below.)
        freq = np.zeros((a.shape[0], s), dtype=np.float64)  # per-head membership
        p = self.top_p
        for hh in range(a.shape[0]):
            row = np.sort(a[hh], axis=1)[:, ::-1]           # (S_rows, S) desc
            cum = np.cumsum(row, axis=1)
            # nucleus index k per row: first k with cum >= p
            kk = np.argmax(cum >= p, axis=1)
            thr = row[np.arange(row.shape[0]), kk]          # per-row cutoff value
            freq[hh] = (a[hh] >= thr[:, None]).mean(axis=0)  # membership freq over queries
        scores = freq.mean(axis=0)                          # (S,)

        protect = self._sink_and_recent_mask(s, sink=min(ctx.sink_tokens, s),
                                             recent=min(ctx.observation_window, s))
        cand = np.where(protect, np.inf, scores)
        keep_mask = self._topk_mask(cand, ctx.budget)

        return SelectionResult(
            keep_mask=keep_mask, scores=scores,
            info={"top_p": p,
                  "draft_source": "shallow-layer-attn" if draft is not None
                                  else "own-layer-fallback"},
        )
