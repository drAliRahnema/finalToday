"""FastGen-inspired per-head hybrid strategy profiling.

Ge et al., "Model Tells You What to Discard: Adaptive KV Cache Compression
for LLMs", ICLR 2024 (arXiv:2310.01801).

Reference: the authors' repo
github.com/machilusZ/FastGen contains only a README that points to the
community reproduction github.com/AnswerDotAI/cold-compress (clone
/tmp/kvrefs/cold-compress @15bb300) -- ``cache.py`` ``KVCacheHybrid`` ("mostly
follows the logic in FastGen") and ``cache_configs/fastgen.yaml``:

  * menu of hybrid strategies, CHEAPEST -> RICHEST (fastgen.yaml):
      special | special_punc | special_punc_heavy_hitter(0.3) |
      special_punc_heavy_hitter_window(0.3, 0.3) | full,  global_tokens=4
  * importance:  ``cum_attn = attn.sum(dim=queries) / (seq_len - input_pos)``
    -- received attention summed over ALL queries, divided by the SCALAR
    ``seq_len - input_pos`` (at prefill input_pos=0, so a flat divisor S);
    the per-column (S-j) reading changes rankings and is not used;
  * per strategy & head, build the keep-mask (global/special/punc columns +
    heavy hitters = top ceil(heavy_hitter_frac * total_len) of cum_attn among
    still-unmasked columns + per-query banded recent window), and score it by
      ``score = mean_over_queries( (attn * mask).sum(axis=columns) )``
    = recovered fraction of the full attention mass (``full`` scores 1.0);
  * per head pick the FIRST (cheapest) strategy with
    ``score >= min_recovery_frac`` (default 0.85) -- boolean argmax over the
    cheapest-first menu;
  * fill mask = the chosen strategy's mask at the LAST query row.

HARNESS ADAPTATION (documented): LayerContext exposes no token ids, so the
``special``/``punc`` columns (which need the vocabulary/subsequence scan) are
replaced by the sink/global tokens (ctx.sink_tokens) and the menu collapses to
4 members preserving the official cost order:
    sink | sink_hh | sink_hh_window | full,
with the official 0.3 heavy-hitter / 0.3 window fractions and 0.85 recovery
target. The resulting
priority set is then trimmed to ctx.budget per head by dropping the
lowest-cum_attn priority tokens (official budgets are recovery-driven, the
harness is token-budget driven).  Token-level ``scores`` = cum_attn averaged
over heads; the final mask need not achieve the profiling target.
"""

from __future__ import annotations

import math

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("fastgen")
class FastGen(EvictionMethod):
    description = (
        "FastGen proxy: per head, score the cheapest-first menu "
        "sink | sink+heavy-hitters(0.3) | sink+hh+window(0.3) | full by "
        "recovered attention mass mean_Q(attn*mask) and keep the first policy "
        "reaching 85% recovery; heavy hitters ranked by avg received attention "
        "sum_Q(attn)/S, with a scalar prefill divisor."
    )
    source = (
        "Ge et al. 2024, ICLR (arXiv:2310.01801) -- adapted menu from "
        "AnswerDotAI/cold-compress KVCacheHybrid + fastgen.yaml (repo "
        "machilusZ/FastGen is README-only); special/punc -> sink (no token "
        "ids in harness), budget trim documented"
    )

    def __init__(self, min_recovery_frac: float = 0.85,
                 heavy_hitter_frac: float = 0.3, recent_window: float = 0.3):
        # official fastgen.yaml defaults
        self.min_recovery_frac = float(min_recovery_frac)
        self.heavy_hitter_frac = float(heavy_hitter_frac)
        self.recent_window = float(recent_window)

    def _cum_attn(self, ctx: LayerContext) -> np.ndarray:
        """Official profile statistic (parity-fixed 25 Nov): attn summed over
        queries divided by the SCALAR ``seq_len - input_pos``; at prefill
        input_pos = 0, i.e. a flat divisor S for every column
        (cold-compress cache.py:1158 -- the earlier per-column (S - j)
        normalisation was our own deviation and changed heavy-hitter ranks)."""
        s = ctx.seq_len
        return ctx.attn.sum(axis=1, dtype=np.float64) / float(s)

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s, h_n = ctx.seq_len, ctx.num_heads
        attn = ctx.attn
        cum = self._cum_attn(ctx)                                 # (H,S)

        sink = ctx.protected()

        # official window length & HH count: fractions of total_len
        w = max(1, int(self.recent_window * s))
        num_hh = max(1, math.ceil(self.heavy_hitter_frac * s))

        chosen: list[str] = []
        priority = np.zeros((h_n, s), dtype=bool)

        menu = ("sink", "sink_hh", "sink_hh_window", "full")
        pos = np.arange(s)
        band = (pos[:, None] >= pos) & (pos[:, None] < pos + w)
        avail = np.flatnonzero(~sink)
        for h in range(h_n):
            # official scores each head against its OWN attention mass
            total_mass = max(attn[h].sum(dtype=np.float64), 1e-12)
            # heavy hitters: top num_hh of cum among still-unmasked columns
            hh_idx = avail[np.argsort(-cum[h, avail], kind="stable")[:num_hh]]
            hh = np.zeros(s, dtype=bool)
            hh[hh_idx] = True

            picks: dict[str, np.ndarray] = {}
            picks["sink"] = sink
            picks["sink_hh"] = sink | hh
            colmask_hh_win = sink | hh                            # columns
            picks["sink_hh_window"] = colmask_hh_win | band[-1]
            picks["full"] = np.ones(s, dtype=bool)

            best = None
            for name in menu:
                if name == "sink_hh_window":
                    rec = attn[h].sum(where=colmask_hh_win | band, dtype=np.float64) / total_mass
                else:
                    m = picks[name]
                    rec = attn[h].sum(where=m, dtype=np.float64) / total_mass
                if rec >= self.min_recovery_frac:
                    best = name
                    break
            if best is None:                                       # 'full' =1.0
                best = "full"
            chosen.append(best)
            priority[h] = picks[best]

        # trim each head's priority to the token budget (official order:
        # priority first, then cum_attn) -- harness budget adaptation
        per_head = np.zeros((h_n, s), dtype=bool)
        for h in range(h_n):
            rank_key = priority[h].astype(np.float64) * 2.0 + cum[h]
            rank_key[sink] = np.inf
            per_head[h] = self._topk_mask(rank_key, ctx.budget)

        scores = cum.mean(axis=0).astype(np.float32)               # (S,)
        keep_mask = self._project_heads(ctx, per_head, scores, sink)
        return SelectionResult(
            keep_mask=keep_mask, per_head_keep_mask=per_head,
            scores=scores,
            info={"min_recovery_frac": self.min_recovery_frac,
                  "heavy_hitter_frac": self.heavy_hitter_frac,
                  "recent_window": self.recent_window,
                  "chosen_policy_per_head": chosen},
        )
