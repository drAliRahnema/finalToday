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
  * Pad slots of the final partial page are NEUTRAL in the envelope
    (official pads with dtype-min AFTER the sign flip); we pad with NaN and
    use nanmin/nanmax.

HARNESS ADAPTATION: Quest is query-aware *sparsity*, not permanent eviction;
we evaluate its selection for the final query as this harness's keep-mask.
The 1/sqrt(d) factor is monotone and omitted from ranking decisions only in
discussion -- we keep it for interpretable scores. The token-level mask keeps
the selected pages (union over heads via the head-max page bound) trimmed to
``ctx.budget`` tokens, ranking inside pages by true received attention.
Because different heads select different pages, the union almost always
exceeds the token budget, so the final trim can drop tokens even from the
always-activated last page when its bound ranks low -- a documented harness
deviation (official keeps whole pages; there is no token budget).
"""

from __future__ import annotations

import math

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("quest")
class Quest(EvictionMethod):
    description = (
        "Official Quest: per-head page (min,max)-envelope upper bounds "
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
        d = max(int(ctx.head_dim), 1)
        pad = n_pages * page - s
        keys = ctx.keys.astype(np.float64)
        if pad:                                        # pad slots -> neutral
            keys = np.concatenate(
                [keys, np.full((ctx.num_heads, pad, keys.shape[-1]), np.nan)],
                axis=1)
        kp = keys.reshape(ctx.num_heads, n_pages, page, d)
        with np.errstate(invalid="ignore"):
            kmin = np.nanmin(kp, axis=2)                           # (H, P, d)
            kmax = np.nanmax(kp, axis=2)
        q = ctx.queries[:, -1, :].astype(np.float64)            # (H, d) current query
        # official elementwise upper bound, per head, per page
        ub = np.where(q[:, None, :] >= 0,
                      q[:, None, :] * kmax, q[:, None, :] * kmin)
        page_scores_h = ub.sum(axis=-1) / math.sqrt(d)          # (H, P)

        pages_needed = min(int(np.ceil(ctx.budget / page)), n_pages)
        # official selection: last page ALWAYS activated; top (pages_needed-1)
        # from the remaining pages, per head.
        per_head = np.zeros((ctx.num_heads, s), dtype=bool)
        if pages_needed >= n_pages:
            page_ids = np.tile(np.arange(n_pages), (ctx.num_heads, 1))
        else:
            rest = page_scores_h[:, : n_pages - 1]
            if pages_needed >= 2:
                chosen_rest = np.argpartition(
                    -rest, pages_needed - 2, axis=1)[:, : pages_needed - 1]
            else:
                chosen_rest = np.zeros((ctx.num_heads, 0), dtype=int)
            page_ids = np.concatenate(
                [chosen_rest, np.full((ctx.num_heads, 1), n_pages - 1)], axis=1)
        for h in range(ctx.num_heads):
            for p in page_ids[h]:
                per_head[h, p * page: min((p + 1) * page, s)] = True

        # token-level reduction: head-max page bound, then in-page true attention
        page_bound = page_scores_h.max(axis=0)                  # (P,)
        token_scores = np.repeat(page_bound, page)[:s].astype(float)
        received = ctx.attn.sum(axis=(0, 1))
        received /= (received.max() + 1e-12)
        token_scores = token_scores + received                  # ranks inside pages
        token_scores[~per_head.any(axis=0)] = -np.inf
        keep_mask = self._topk_mask(token_scores, ctx.budget)
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={"page_size": page, "pages_activated": pages_needed},
        )
