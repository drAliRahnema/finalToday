"""Quest.

Tang et al., "Quest: Query-Aware Sparsity for Efficient Long-Context LLM
Inference", ICML 2024. https://github.com/mit-han-lab/quest

OFFICIAL ALGORITHM (quest/utils + kernels; reference torch impl in
quest/tests/test_approx_attention.py::_ref_self_approx_attention):
  * The KV cache is NEVER evicted; it is split into fixed-size PAGES
    (page_size keys) and each page stores elementwise key MIN and MAX
    envelopes.
  * For the CURRENT query of EACH HEAD independently:
        upper_bound(page) = sum_j  ( q_j >= 0 ? q_j * kmax_j
                                                 : q_j * kmin_j ) / sqrt(d)
    (an upper bound on max_{k in page} q.k, tightest elementwise).
  * Per head, the top-``page_budget`` pages by upper bound are activated,
    EXCEPT the last (current) page is ALWAYS taken: the official reference
    (test_approx_attention.py L79-91) slices off the final page, top-k's
    ``page_budget - 1`` pages from the rest, then appends the last page.
    * Only real keys enter the envelope of a partial page.

HARNESS ADAPTATION: Quest is query-aware *sparsity*, not permanent eviction;
we evaluate its selection for the final query as this harness's keep-mask.
The 1/sqrt(d) factor is monotone and omitted from ranking decisions only in
discussion -- we keep it for interpretable scores. The token-level mask keeps
the selected pages (union over heads via the head-max page bound) trimmed to
``ctx.budget`` tokens, ranking inside pages by true received attention. Count
the last page by its actual length when calculating how many pages to open.
Because different heads select different pages, the union almost always
exceeds the token budget, so the final trim can drop tokens even from the
always-activated last page when its bound ranks low -- a documented harness
deviation (official keeps whole pages; there is no token budget).
"""

from __future__ import annotations

import math

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


def page_bounds(keys: np.ndarray, query: np.ndarray, page: int) -> np.ndarray:
    """Return signed query bounds for each real page, including a ragged tail."""
    starts = np.arange(0, keys.shape[-2], page)
    lo = np.minimum.reduceat(keys, starts, axis=-2)
    hi = np.maximum.reduceat(keys, starts, axis=-2)
    q = query[..., None, :]
    return (q * np.where(q >= 0, hi, lo)).sum(axis=-1) / math.sqrt(keys.shape[-1])


@register("quest")
class Quest(EvictionMethod):
    description = (
        "Quest eviction proxy: per-head page (min,max)-envelope upper bounds "
        "sum_j max(q_j*kmax_j, q_j*kmin_j)/sqrt(d); top pages per head with "
        "the last (current) page always included."
    )
    source = "Tang et al. 2024, ICML -- github.com/mit-han-lab/quest"

    def __init__(self, page_size: int = 16):
        self.page_size = page_size

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s = ctx.seq_len
        page = max(int(self.page_size), 1)
        n_pages = int(np.ceil(s / page))
        q = ctx.queries[:, -1, :].astype(np.float64)
        page_scores_h = page_bounds(ctx.keys, q, page)
        last_size = s - (n_pages - 1) * page
        pages_needed = int(ctx.capacity > 0) + math.ceil(max(0, ctx.capacity - last_size) / page)
        active = np.zeros_like(page_scores_h, dtype=bool)
        if pages_needed:
            active[:, -1] = True
            for h in range(ctx.num_heads):
                active[h, :-1] = self._topk_mask(page_scores_h[h, :-1], pages_needed - 1)
        per_head = np.repeat(active, page, axis=1)[:, :s]

        # token-level reduction: head-max page bound, then in-page true attention
        page_bound = page_scores_h.max(axis=0)                  # (P,)
        token_scores = np.repeat(page_bound, page)[:s].astype(float)
        received = ctx.attn.sum(axis=(0, 1), dtype=np.float64)
        order = np.lexsort((np.arange(s), -received, -token_scores, ~per_head.any(axis=0)))
        keep_mask = np.zeros(s, dtype=bool)
        keep_mask[order[:ctx.capacity]] = True
        # Report bounds for every page with a bounded in-page tiebreaker.
        gaps = np.diff(np.unique(page_bound))
        scale = 0.5 * float(gaps.min()) if gaps.size else 1.0
        token_scores += scale * received / max(float(received.max()), 1e-12)
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={"page_size": page, "pages_activated": pages_needed},
        )
