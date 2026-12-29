"""MMR-Greedy: redundancy-aware greedy KV selection (research/idea7.md).

INTERNAL PROPOSAL (not a published implementation)
---------------------------------------------------
Source: research/idea7.md -- "انتخاب حریصانه‌ی آگاه از افزونگی"
(redundancy-aware greedy selection).  The proposal replaces naive top-k by
a greedy Maximal-Marginal-Relevance procedure over token importances:

    S <- {};  repeat budget times:
        t* = argmax_t  imp(t) - lambda * max_{j in S} cos(k_t, k_j)
        S  <- S u {t*}

so a token that is nearly a copy (in key space) of an already-selected one
is penalised by lambda * cosine-similarity; the marginal gain of redundant
tokens decays, approximating the submodular coverage objective F(S) of
research/proposal.md.  lambda is a hyperparameter (the proposal requires
Nested-CV tuning; 0.5 is a neutral default).

The companion Taylor/gradient importance imp(t) ~ |h_t . dL/dh_t| needs a
backward pass, which the offline per-layer harness does not expose, so the
harness surrogate below is the label-free accumulated attention mass each
token receives (column sums of the causal attention matrix, max over
heads) -- the same signal H2O uses, fed through the NEW greedy rule which
is idea7's actual contribution.

HARNESS ADAPTATION
------------------
Similarity uses the head-mean L2-normalised key vectors (cosine).  Sink
tokens are admitted first (they dominate every context), then the greedy
loop fills the remaining budget over all other positions.  Token-level
selection (no per-head masks): the proposal's set function F(S) is defined
over tokens, shared across heads.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("mmr_greedy")
class MMRGreedy(EvictionMethod):
    method_name = "mmr_greedy"
    description = (
        "Idea-7 greedy selection: repeatedly keep argmax importance minus "
        "lambda * max cosine-similarity to already-kept keys (redundancy-"
        "aware submodular-style selection instead of plain top-k)."
    )
    source = "research/idea7.md (redundancy-aware greedy, lambda-penalised)"

    #: redundancy penalty weight (proposal: tune via Nested CV)
    lam: float = 0.5

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s = ctx.seq_len
        budget = int(min(max(ctx.budget, 0), s))
        sink = min(max(int(ctx.sink_tokens), 0), budget)

        # ---- label-free importance surrogate: received attention mass ----
        imp = ctx.attn.sum(axis=1).max(axis=0)            # (S,)

        # Compute only the cosine rows selected by the greedy procedure.
        kbar = ctx.keys.mean(axis=0)                      # (S, D)
        norms = np.linalg.norm(kbar, axis=1, keepdims=True)
        kn = kbar / np.maximum(norms, 1e-12)

        lam = self.lam if self.lam >= 0 else 0.0
        chosen: list[int] = list(range(sink))
        redundant = np.zeros(s, dtype=np.float64)         # max sim to chosen
        if sink > 0:
            redundant = (kn[:sink] @ kn.T).max(axis=0)
        cand = np.ones(s, dtype=bool)
        cand[:sink] = False
        while len(chosen) < budget:
            eff = imp - lam * redundant
            eff = np.where(cand, eff, -np.inf)
            t = int(np.argmax(eff))
            if not np.isfinite(eff[t]):
                break
            chosen.append(t)
            cand[t] = False
            similarity = np.einsum("ij,j->i", kn, kn[t])
            redundant = similarity if len(chosen) == 1 else np.maximum(redundant, similarity)

        keep = np.zeros(s, dtype=bool)
        keep[chosen] = True
        return SelectionResult(
            keep_mask=keep,
            scores=imp,
            info={
                "lambda": lam,
                "importance": "received-attention-mass (Taylor-imp surrogate)",
                "algorithm": "mmr-greedy-redundancy-aware",
            },
        )
