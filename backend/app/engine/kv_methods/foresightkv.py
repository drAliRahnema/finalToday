"""ForesightKV -- Golden Eviction (OFFICIAL label-generation algorithm).

Paper: Dong et al., "ForesightKV: Optimizing KV Cache Eviction for Reasoning
Models by Learning Long-Term Contribution", ICML 2026, arXiv 2602.03203.
Official repo: github.com/1190303125/ForesightKV.  (Our previous docstring
carried a wrong title from an internal note; the real paper/code were
verified on 2026-10-31 from the cloned repo.)

The *served* scorer is a trained per-layer MLP (SelectionModel) delivered
inside the reasoning checkpoints -- unusable offline.  The paper's
label-free supervisor, **Golden Eviction**, IS released as source:
``supervised_training/train.py`` :: pad_query_blocks (L97),
reduce_attention_scores (L144), collect_eviction_schedule (L110).
This file implements exactly that algorithm:

OFFICIAL (verified line-by-line):
  * Rows of the softmaxed attention matrix are ZERO-PADDED (query dim) to a
    multiple of ``window_size`` (W) and split into blocks of W queries.
  * Block grid trimmed by ``start_block = 1 + budget // W`` -- blocks whose
    queries do not live beyond ~budget+W are not 'future'.  Official
    quirk kept verbatim: with W not dividing the budget the grid floors to
    W-aligned query offsets.
  * Block score a~_j = MEAN over the W queries of the block AND mean over
    the query heads of each KV group (Eq. 3/4, 'average pooling' confirmed
    by torch.mean(torch.mean(...)) in code; GQA-collapse makes the group
    pooling identity in this per-head harness).
  * Eviction rounds (collect_eviction_schedule): candidates are the cache
    slots except the trailing freshly-generated window (official caches
    ``budget + W`` slots and slices ``[:, :budget]``); from them the W
    pairs with the smallest FUTURE score

        alpha_i = max over blocks j >= step_idx of a~_j(i)      (Eq. 5)

    are evicted, survivors carry to the next round, step_idx += 1, until
    the cache fits ``budget + W``.
  * NO sink: the official ForesightKV.__init__ never consumes
    ``first_tokens``; nothing protects the prefix.

HARNESS ADAPTATION (documented deviations):
  * static cache: all S queries already exist here, so we run the same
    rounds on the fixed block-score matrix, protecting the LAST W tokens as
    the 'fresh window' every round (their official equivalents arrive after
    each eviction and are never evicted yet); rounds repeat until the
    per-head cache fits the budget;
  * exact lowest-score eviction instead of the served system's stochastic
    Top-2L softmax-multinomial sampling (Eq. 2 -- served-side only; same
    determinisation as every other method in this zoo);
  * per-head survivor sets are unioned and trimmed to the shared layer
    budget by the future score, with the final window pinned;
  * no blocks after start_block (short traces) -> keep last budget tokens
    (the official schedule evicts nothing either).
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


def _block_scores(attn: np.ndarray, window: int) -> np.ndarray:
    """Official pad_query_blocks + block mean. Returns (h, nb, S)."""
    h, s_q, s_k = attn.shape
    nb = (s_q + window - 1) // window
    ap = np.zeros((h, nb * window, s_k), dtype=np.float64)
    ap[:, :s_q, :] = attn
    return ap.reshape(h, nb, window, s_k).mean(axis=2)


def _run_rounds(bs_h: np.ndarray, budget: int, window: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """Official collect_eviction_schedule for one head's (nb, S) matrix.

    Returns (survivor key indices ascending, last-round alpha over the
    last round's candidates [-inf elsewhere]).
    """
    nb = bs_h.shape[0]
    idx = np.arange(bs_h.shape[1])
    step = 0
    alpha = np.full(bs_h.shape[1], -np.inf)
    while len(idx) > budget and nb > 0:
        length = len(idx)
        cand_end = max(length - window, 0)             # fresh window pinned
        k = min(window, length - budget, cand_end)     # official batch = W
        if k <= 0:
            break
        j = min(step, nb - 1)
        data2 = bs_h[j:, idx[:cand_end]].max(axis=0)   # future max, Eq. 5
        evict_local = np.argpartition(data2, k - 1)[:k]
        alpha = np.full(bs_h.shape[1], -np.inf)
        alpha[idx[:cand_end]] = data2
        idx = np.delete(idx, evict_local)
        step += 1
    return idx, alpha


@register("foresightkv")
class ForesightKV(EvictionMethod):
    method_name = "foresightkv"
    description = (
        "ForesightKV Golden Eviction (official supervised_training/train.py): "
        "block-mean future attention, max over future blocks from a grid "
        "starting at 1+budget//W, iterative worst-batch eviction with the "
        "fresh window pinned; no sink."
    )
    source = "Dong et al. 2026 (ICML), arXiv 2602.03203 -- supervised_training/train.py"

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        h, s = ctx.num_heads, ctx.seq_len
        W = max(1, int(ctx.observation_window))
        budget = int(min(max(ctx.budget, 0), s))

        bs = _block_scores(np.asarray(ctx.attn, dtype=np.float64), W)
        start_block = 1 + budget // W                  # official grid trim
        bs = bs[:, start_block:, :]                    # (h, nb', S)

        per_head = np.zeros((h, s), dtype=bool)
        if bs.shape[1] == 0:                           # no future blocks
            per_head[:, max(s - budget, 0):] = True
            return SelectionResult(
                keep_mask=per_head.any(axis=0),
                per_head_keep_mask=per_head,
                scores=np.arange(s, dtype=np.float64) - s,
                info={"variant": "official-golden-eviction", "blocks": 0},
            )

        all_max = bs.max(axis=1)                       # (h, S) step-0 alpha
        score_h = np.zeros((h, s), dtype=np.float64)
        for hi in range(h):
            surv, alpha = _run_rounds(bs[hi], budget, W)
            per_head[hi, surv] = True
            score_h[hi] = np.where(np.isfinite(alpha), alpha, all_max[hi])

        token_scores = score_h.mean(axis=0)            # (S,)

        keep = per_head.any(axis=0)
        over = int(keep.sum()) - budget
        if over > 0:
            rank = token_scores.copy()
            rank[max(s - W, 0):] = np.inf              # fresh window pinned
            cand = np.flatnonzero(keep)
            weak = cand[np.argpartition(rank[cand], over - 1)[:over]]
            keep[weak] = False

        return SelectionResult(
            keep_mask=keep,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={
                "variant": "official-golden-eviction",
                "window": W,
                "start_block": int(start_block),
                "blocks_after_start": int(bs.shape[1]),
            },
        )
