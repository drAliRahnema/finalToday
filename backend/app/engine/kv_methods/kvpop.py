"""KVpop: "KVpop -- Key-Value Cache Compression with Predictive Online
Pruning" (Hauzenberger, Schmidinger, ..., Hochreiter).

OFFICIAL ALGORITHM
------------------
Source: arXiv 2607.05061v1 (verified 2026-10-31 against the full HTML; NOTE a
different paper in our earlier notes shares the name KVpop, arXiv 2511.06897
-- the future-attention target is the same in both).  The paper distils a
teacher into an online scorer, so this file implements the LABEL-FREE TEACHER
-- exactly what the scorer is trained to reproduce:

  Eq. (2) future-attention target, per (kv head h, query head g):
      m_t^(h,g) = (1 / N_t) * sum_{d = t+w}^{S-1} p_{d->t}^(h,g),
      N_t = max(1, S - (t + w))            (p_{d->t} = A[d, t], matrix column)
  Eq. (3) raw utility r_t = Agg_g[ log(eps + m_t) ],  Agg = max;
  Eq. (5)/(18) EFFICIENT ranking (teacher AND student, shared rule):
      eff_t(q) = r_t + floor((q - t) / n) * log(gamma_h),  gamma_h in (0,1)
  Eq. (20) at fixed query q (n = 1) the ranking is the static priority
      r_bar_t = r_t - t * log(gamma_h)     (recency bias: keeps hot tokens
                                            from squatting cache slots)
  The teacher keeps the top-k of the eligible band E(q) = {t : s <= t <= q-w}
  under eff; sink region + protected recent window w are never ranked.

HARNESS ADAPTATION
------------------
gamma_h is LEARNED per kv head (log-interpolated in [gamma_min, gamma_max],
Eq. 21); no untrained default is published, so gamma is a documented
constructor default (0.99, n = 1).  We rank at the final position q = S-1,
i.e. candidates are exactly tokens that exited the protected window.  w =
ctx.observation_window; head axis of LayerContext plays the (h, g) query
heads, Agg_g=max taken across them for the token-level scores.  Sink and
recent window protected (clamped when the budget cannot afford both,
mirroring the paper's tight-budget regime); mask = union across heads trimmed
to the layer budget by head-max effective score.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("kvpop")
class KVpop(EvictionMethod):
    method_name = "kvpop"
    description = (
        "KVpop teacher: mean FUTURE attention m_t from queries >= w ahead "
        "(Eq. 2), utility log(eps+m) max-aggregated over heads (Eq. 3), "
        "ranked with the official temporal-decay effective score "
        "r_t - t*log(gamma) (Eq. 5/20); sink + recent window protected."
    )
    source = (
        "Hauzenberger et al., arXiv 2607.05061 (Eq. 2/3/5/20, full-text "
        "verified); gamma_h is learned officially -- harness default 0.99 "
        "documented"
    )

    def __init__(self, gamma: float = 0.99, decay_step: int = 1,
                 eps: float = 1e-8):
        # paper: gamma_h learned per kv head in (0,1), n = decay step size
        if not 0.0 < gamma < 1.0:
            raise ValueError("gamma must be in (0, 1)")
        self.gamma = float(gamma)
        self.decay_step = max(1, int(decay_step))
        self.eps = float(eps)

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        h, s = ctx.num_heads, ctx.seq_len
        w = max(1, min(int(ctx.observation_window), s))
        budget = int(min(max(ctx.budget, 0), s))

        # ---- Future-attention target: m_t = mean_{d >= t+w} A[d, t] ----
        # mask_future[d, t] == 1  iff  d >= t + w  (strictly-future queries
        # for column t).  Column sums of the causal matrix give p_{d->t}.
        if s > w:
            mask_future = np.tril(np.ones((s, s), dtype=np.float32), k=-w)
        else:  # pragma: no cover - degenerate sequence
            mask_future = np.zeros((s, s), dtype=np.float32)
        colsum = np.einsum("hdt,dt->ht", ctx.attn, mask_future)  # (h, s)
        count = mask_future.sum(axis=0)                     # (s,) = N_t
        future = colsum / np.maximum(count, 1.0)[None, :]   # (h, s)
        # Positions with no future queries (t >= S - w) score 0 naturally.

        # ---- Eq. 3 raw utility + Eq. 5/20 effective (age-decayed) score ----
        raw = np.log(self.eps + future)                     # (h, s)
        age = np.floor((s - 1 - np.arange(s)) / self.decay_step)
        eff = raw + age[None, :] * np.log(self.gamma)       # rank at q = S-1

        # ---- Three-region cache: sink | candidates | recent window ----
        sink = min(int(ctx.sink_tokens), s, budget)
        free = max(budget - sink, 0)
        # Paper regime: the full window w is protected.  When the free
        # budget cannot leave a non-zero long-term quota (free <= w), the
        # protected window shrinks to half the free budget so the
        # future-attention selection never degenerates into plain
        # StreamingLLM sink+recent (harness adaptation for tight budgets).
        recent = w if free > w else free // 2
        st = s - recent                                     # recent start
        cand_lo, cand_hi = sink, min(st, s)
        n_cand = max(0, cand_hi - cand_lo)
        k = max(0, budget - sink - recent)

        per_head = np.zeros((h, s), dtype=bool)
        per_head[:, :sink] = True
        per_head[:, st:s] = True
        if n_cand > 0 and k > 0:
            cand = eff[:, cand_lo:cand_hi]
            kk = min(k, n_cand)
            top = np.argpartition(-cand, kk - 1, axis=1)[:, :kk]
            rows = np.arange(h)[:, None]
            per_head[rows, top + cand_lo] = True

        scores = eff.max(axis=0)
        # token-level reduction of the per-head teacher selections: sink and
        # window are protected by the cache layout itself (NEVER trimmable),
        # the long-term quota is filled by the head-max effective score
        # WITHIN the candidate band only -- exact budget, no post-hoc trim
        # (a global trim would drop the window, whose log(eps) eff is lowest).
        token_keep = np.zeros(s, dtype=bool)
        token_keep[:sink] = True
        token_keep[st:s] = True
        cand_rank = np.full(s, -np.inf)
        if n_cand > 0 and k > 0:
            cand_rank[cand_lo:cand_hi] = scores[cand_lo:cand_hi]
            token_keep |= self._topk_mask(cand_rank, min(k, n_cand))

        return SelectionResult(
            keep_mask=token_keep,
            per_head_keep_mask=per_head,
            scores=scores,
            info={
                "future_horizon": w,
                "candidates": n_cand,
                "longterm_quota": k,
                "gamma": self.gamma,
                "decay_step": self.decay_step,
                "algorithm": "kvpop-teacher-eq2-3-5",
            },
        )
