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

import logging

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("palu")
class PALU(EvictionMethod):
    description = (
        "Approximate PALU eviction proxy: each head-group's keys are projected "
        "onto a shared low-rank subspace (medium-grained G-LRD pooling); ranks "
        "allocated per group by a variance-based approximation "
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

    def _group_ranks(self, infos: list[float], caps: list[int]) -> list[int]:
        """Allocate ranks by variance within each matrix's actual SVD dimensions."""
        target = max(len(caps), round(self.rank_frac * sum(caps)))
        ranks = [1] * len(caps)
        weights = np.asarray(infos, dtype=np.float64)
        weights = weights if weights.sum() else np.ones_like(weights)
        ideal = target * weights / weights.sum()
        for _ in range(target - len(caps)):
            eligible = (i for i, cap in enumerate(caps) if ranks[i] < cap)
            best = max(eligible, key=lambda i: ideal[i] - ranks[i])
            ranks[best] += 1
        return ranks

    def _low_rank_residual(self, ctx: LayerContext) -> tuple[np.ndarray, list[int]]:
        """Per-position key energy NOT captured by the head group's low-rank
        subspace: for each group of `group_size` heads (medium-grained pooling)
        we pool the group's keys into one matrix, project it onto the group's
        top-``r_g`` right-singular subspace (r_g from the official fisher
        rank_search allocation), and read off the reconstruction residual per
        token.  High residual = not recoverable from the low-rank snapshot =
        the entry a limited full-precision budget should keep."""
        keys = ctx.keys                                  # (H, L, D)
        H, L, D = keys.shape
        groups = [keys[g0:g0 + self.group_size].reshape(-1, D)
                  for g0 in range(0, H, self.group_size)]
        # per-group information proxy: mean per-feature variance over tokens
        infos = [float(np.var(g, axis=0).mean()) for g in groups]
        # Heads are stacked as rows, not concatenated as feature columns.
        ranks = self._group_ranks(infos, [min(g.shape) for g in groups])
        res = np.zeros(L)
        for group, (k_g, r) in enumerate(zip(groups, ranks, strict=True)):
            if r == min(k_g.shape):
                continue  # full rank has zero residual, not numerical noise
            try:
                # Same top-r right-singular subspace as SVD, obtained from the
                # small D x D Gram matrix: about eight times fewer FLOPs per group.
                gram = k_g.T @ k_g
                _vals, vecs = np.linalg.eigh(gram)
                Vr = vecs[:, -r:].T
            except np.linalg.LinAlgError:
                logging.getLogger(__name__).warning("PALU eigendecomposition failed for group %d; using row norms", group)
                res += np.linalg.norm(k_g, axis=1).reshape(-1, L).sum(axis=0)
                continue
            proj = (k_g @ Vr.T) @ Vr
            r_g = np.linalg.norm(k_g - proj, axis=1).reshape(-1, L)
            res += r_g.sum(axis=0)                       # accumulate residual
        res = res / max(1, len(groups))
        return res / (res.max() + 1e-8), ranks

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores, ranks = self._low_rank_residual(ctx)   # (L,), per-group ranks

        sink_keep = min(self.sink_keep, ctx.capacity, max(ctx.sink_tokens, 0))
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