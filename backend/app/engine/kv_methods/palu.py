"""PALU (approximate eviction proxy).

Chang et al., "PALU: Compressing KV-Cache with Low-Rank Projection",
ICLR 2025. https://github.com/shadowpa0327/palu

PALU does not evict tokens; it shrinks the *hidden dimension* of the KV cache.
Each layer's key/value linear projection is factored into a low-rank form
(W = U R, U in R^{d x r}, R in R^{r x d_out}); at runtime the small low-rank
intermediate R is cached and the full key/value vector is reconstructed on the
fly.  The projection is **grouped over heads** (a medium-grained low-rank
decomposition): a few heads share one low-rank projector, and a *rank search*
(Fisher-weighted, G-LRD) assigns each group a rank proportional to the
information those heads carry, so information-heavy groups get a larger
budget.

Projection onto this harness's *token-budget* interface: the ``budget`` kept
tokens represent the full-dim entries (a low-rank cache still stores the full
sequence at reduced dim, so a token-level proxy is inherently lossy).  We keep
the positions that a low-rank projection would represent least accurately --
the *high-rank / high-variance* key vectors (large energy in the tail singular
spectrum), since those are exactly what the small low-rank subspace cannot
capture -- plus the attention-sink prefix.  Ranks are allocated per head-group
proportionally to that group's key energy (Fisher/G-LRD surrogate: groups
carrying more information get more of the low-rank budget *and* correspondingly
we keep more of their hard-to-recover tokens full-dim).
"""

from __future__ import annotations

import math

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("palu")
class PALU(EvictionMethod):
    description = (
        "Approximate PALU eviction proxy: each head-group's keys are projected "
        "onto a shared low-rank subspace (medium-grained G-LRD pooling); ranks "
        "allocated per group by the official fisher rank_search formula "
        "(proportional to group information, floor + largest-remainder top-up, "
        "capped at the group rank).  Kept tokens = sink prefix + the key "
        "vectors the low-rank subspaces recover worst (largest residual)."
    )
    source = (
        "Chang et al. 2025, ICLR -- github.com/shadowpa0327/palu "
        "(APPROXIMATE eviction proxy -- PALU is a low-rank dimension compressor, "
        "see docstring)"
    )

    def __init__(self, rank_frac: float = 0.25, group_size: int = 4, sink_keep: int = 4):
        # fraction of head_dim a single head's key is projected down to
        self.rank_frac = max(0.05, min(float(rank_frac), 1.0))
        # number of heads sharing one low-rank projector (medium-grained LRD)
        self.group_size = max(1, int(group_size))
        self.sink_keep = max(0, int(sink_keep))

    def _group_ranks(self, infos: list) -> list:
        """Official fisher rank_search allocation (palu/rank_search.py):
        ``rank_float_g = target_rank * fisher_g / fisher_sum`` -> floor (capped
        at the group dim), then one-by-one top-up to the target in decreasing
        order of (rank_float - assigned) -- largest remainder.  ``fisher_g`` is
        replaced by the group's key information proxy (mean feature variance,
        Fisher's expected-squared-gradient surrogate on calibrated activations).
        """
        n_g = len(infos)
        # official: lr_group_dims = group_size*head_dim per group; target_rank =
        # total_rank * param_ratio_target over ALL groups of the module
        cap = max(1, int(self.group_size * self.svd_rank_cap))
        target = self.rank_frac * cap * n_g
        total = sum(infos) + 1e-12
        floats = [target * f / total for f in infos]
        ranks = [min(cap, int(fl)) for fl in floats]
        order = sorted(range(n_g), key=lambda i: floats[i] - ranks[i],
                       reverse=True)
        dif = int(round(target - sum(ranks)))
        while dif > 0:
            progressed = False
            for i in order:
                if ranks[i] < cap:
                    ranks[i] += 1
                    dif -= 1
                    progressed = True
                    if dif == 0:
                        break
            if not progressed:
                break
        return [max(1, r) for r in ranks]

    def _low_rank_residual(self, ctx: LayerContext):
        """Per-position key energy NOT captured by the head group's low-rank
        subspace: for each group of `group_size` heads (medium-grained pooling)
        we pool the group's keys into one matrix, project it onto the group's
        top-``r_g`` right-singular subspace (r_g from the official fisher
        rank_search allocation), and read off the reconstruction residual per
        token.  High residual = not recoverable from the low-rank snapshot =
        the entry a limited full-precision budget should keep."""
        keys = ctx.keys                                  # (H, L, D)
        H, L, D = keys.shape
        self.svd_rank_cap = D
        groups = [keys[g0:g0 + self.group_size].reshape(-1, D)
                  for g0 in range(0, H, self.group_size)]
        # per-group information proxy: mean per-feature variance over tokens
        infos = [float(np.var(g, axis=0).mean()) for g in groups]
        ranks = self._group_ranks(infos)
        res = np.zeros(L)
        for k_g, r, g0 in zip(groups, ranks, range(0, H, self.group_size)):
            r = min(r, D)
            try:
                # exact reference path: numpy SVD (fast: ~20 ms for 1536 x 128)
                _u, _s, vh = np.linalg.svd(k_g, full_matrices=False)
                Vr = vh[:r]
            except np.linalg.LinAlgError:
                res += np.linalg.norm(keys[g0:], axis=-1).sum(axis=(0, 1))
                continue
            proj = k_g @ (Vr.T @ Vr)
            r_g = np.linalg.norm(k_g - proj, axis=1).reshape(-1, L)
            res += r_g.sum(axis=0)                       # accumulate residual
        res = res / max(1, len(groups))
        return res / (res.max() + 1e-8), ranks

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores, ranks = self._low_rank_residual(ctx)   # (L,), per-group ranks

        sink_keep = min(self.sink_keep, ctx.seq_len)
        sink_mask = np.zeros(ctx.seq_len, dtype=bool)
        sink_mask[:sink_keep] = True

        remaining = max(ctx.budget - int(sink_mask.sum()), 0)
        s = scores.copy()
        s[sink_mask] = -np.inf
        keep_mask = sink_mask | self._topk_mask(s, remaining)

        return SelectionResult(
            keep_mask=keep_mask, scores=scores,
            info={"rank_frac": self.rank_frac,
                  "group_size": self.group_size,
                  "sink_keep": sink_keep,
                  "group_ranks": ranks},
        )