"""DUET -- bias-aware bidirectional attention + dynamic cache budget.

Wang et al., "DUET: You Don't Need Pre-computation for KV Cache Eviction",
arXiv:2502.00507.  Official repo https://github.com/wangjiakeprime/DUET
returned 404 (repo removed/unpublished) when checked on 2026-10-31 -- unlike
this file, every other method in this package was code-verified against its
official repo.  Following the kivi/palu precedent this is a DOCUMENTED
APPROXIMATION written from the paper's published description only.

PAPER DESCRIPTION (arXiv:2502.00507, verbatim design, not code-verified):
  A training-free, pre-computation-free eviction scheme with two components:
  (1) BIAS-AWARE BIDIRECTIONAL ATTENTION (BA): score each cached token by
      combining the attention it has RECEIVED from other tokens (forward
      accumulated attention, the H2O-style signal) with attention it points
      OUTWARD to non-local context ("backward" / broadcast term), correcting
      the length/recency bias so early tokens are not systematically
      under-scored;
  (2) DYNAMIC CACHE BUDGET via TWO-TIME-SCALE head grouping: heads whose
      attention is long-range/global (they keep consulting distant context)
      are PIVOTAL and receive most of the cache; heads whose attention stays
      local (a short sliding span) are ERASABLE and survive on a tiny
      sink+recent budget.

HARNESS ADAPTATION (all signals real, per-layer, from ctx.attn):
  * forward term  : per-token received attention (head-mean colsum of attn),
    exactly the accumulated score H2O uses;
  * backward term : per-token ATTENDED-OUT mass beyond its local window --
    row t of attn summed over columns < t - W (head-mean); bias correction =
    divide by the number of eligible older positions, so short early rows
    are not penalized (this stands in for the paper's bias-aware axis since
    the official normalisation code is unavailable);
  * head grouping : a head's long-range share = mean over queries of its
    out-of-window attended mass; heads below the median are ERASABLE and get
    ``erasable_share`` (10%) of the per-head pool (window + tiny quota),
    PIVOTAL heads split the remaining pool in proportion to their long-range
    share; each head then keeps its own top-quota tokens by the BA score;
  * token mask    : head union trimmed to ctx.budget, sink+window forced.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("duet")
class DUET(EvictionMethod):
    description = (
        "DOCUMENTED APPROXIMATION (official repo 404, see docstring): DUET's "
        "bias-aware bidirectional score (received attention + bias-corrected "
        "out-of-window attended-out mass) with two-time-scale head grouping -- "
        "long-range heads keep most of the budget, local heads shrink to "
        "sink+recent."
    )
    source = ("Wang et al. 2025, arXiv:2502.00507 -- github.com/wangjiakeprime/"
              "DUET (unreachable 2026-10-31; paper-description approximation)")

    def __init__(self, local_window: int = 32, erasable_share: float = 0.10,
                 fwd_w: float = 1.0, bwd_w: float = 1.0):
        self.local_window = local_window
        self.erasable_share = erasable_share
        self.fwd_w = fwd_w
        self.bwd_w = bwd_w

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        a = ctx.attn.astype(np.float64)          # (H,S,S) causal rows sum 1
        h, s = ctx.num_heads, ctx.seq_len
        w = min(self.local_window, s)

        # forward: received attention per key token (head-mean colsum)
        fwd = a.sum(axis=1).mean(axis=0)         # (S,)
        # backward: mass row t sends to cols < t-w, bias-corrected by count
        rows = np.zeros((h, s), dtype=np.float64)
        cnt = np.zeros((h, s), dtype=np.float64)
        for t in range(w + 1, s):
            rows[:, t] = a[:, t, : t - w].sum(axis=1)
            cnt[:, t] = max(t - w, 1)
        bwd_h = rows / np.maximum(cnt, 1.0)      # (H,S)
        lr_h = bwd_h.mean(axis=1)                # head long-range share (H,)
        bwd = bwd_h.mean(axis=0)                 # (S,)

        def _z(v: np.ndarray) -> np.ndarray:
            return (v - v.mean()) / (v.std() + 1e-12)

        scores = self.fwd_w * _z(fwd) + self.bwd_w * _z(bwd)
        scores = np.clip(scores, 0.0, None)
        scores_h = self.fwd_w * _z(a.sum(axis=1)) + self.bwd_w * _z(bwd_h)

        protect = self._sink_and_recent_mask(s, sink=min(ctx.sink_tokens, s),
                                             recent=w)
        # two-time-scale head grouping at the median long-range share
        pivotal = lr_h >= np.median(lr_h)
        base = max(ctx.budget - w, 0)
        pool = h * base
        n_era = int((~pivotal).sum()) or 1
        n_piv = int(pivotal.sum()) or 1
        era_pool = max(int(round(pool * self.erasable_share)), n_era)
        piv_pool = max(pool - era_pool, n_piv)
        era_quota = max(era_pool // n_era, 1)
        # pivotal quotas proportional to long-range share (largest-remainder)
        lr_p = np.maximum(lr_h[pivotal], 1e-12)
        ideal = piv_pool * lr_p / lr_p.sum()
        quotas_p = np.floor(ideal).astype(int)
        rem = piv_pool - int(quotas_p.sum())
        if rem > 0:
            order = np.argsort(-(ideal - quotas_p))
            quotas_p[order[:rem]] += 1
        quotas = np.zeros(h, dtype=int)
        quotas[pivotal] = np.maximum(quotas_p, 1)
        quotas[~pivotal] = era_quota

        per_head = np.zeros((h, s), dtype=bool)
        for hh in range(h):
            per_head[hh] = self._topk_mask(scores_h[hh].copy(),
                                           int(quotas[hh])) | protect

        union = per_head.any(axis=0) | protect
        if union.sum() > ctx.budget:
            cand = np.where(protect, np.inf, scores)
            keep_mask = self._topk_mask(cand, ctx.budget) | protect
        else:
            keep_mask = union

        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=scores,
            info={"pivotal_heads": int(pivotal.sum()),
                  "erasable_heads": int((~pivotal).sum()),
                  "head_lr_share": [round(float(x), 4) for x in lr_h[:16]]},
        )
