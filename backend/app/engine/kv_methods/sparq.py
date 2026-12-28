"""SparQ Attention.

Ribar et al., "SparQ Attention: Bandwidth-Efficient LLM Inference",
ICML 2024. https://github.com/graphcore-research/sparq-gpt-fast

OFFICIAL ALGORITHM (sparq.py::sparq_attn, stage 1 = the token-selection step):
  * r = round(head_dim / ratio) with the OFFICIAL default ratio=8 (i.e. the
    12.5% strongest query channels, not 25%).
  * Per head (NOT averaged across heads): take the r query channels with the
    largest |q_j|, compute the partial logits
    ``QK_hat = Q[i1] . K[i1]^T`` restricted to those channels, apply the
    causal mask, and a *scaled* softmax whose scale estimates the mass of the
    dropped channels:
        scale = sqrt(head_dim * sum(|q[i1]|) / sum(|q|))
        s_hat = softmax(QK_hat / scale)              (see _scaled_softmax)
  * The top-k keys by s_hat are then re-scored with the FULL query (stage 2)
    and attended; the rest is replaced by a running V-mean.

HARNESS ADAPTATION: stage 1's per-head ranking is exactly the "which tokens
survive" decision we can measure, so per head we keep top-k of the official
partial-channel softmax score (k = budget), expose it via
``per_head_keep_mask``, and reduce to a token mask by votes + partial score.
Stage 2's full re-scoring is reflected by re-ranking the union with the true
dot product q.k before trimming to ``ctx.budget``.
"""

from __future__ import annotations

import math

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("sparq")
class SparQ(EvictionMethod):
    description = (
        "Official SparQ stage 1: per head, softmax over partial logits built "
        "from the r=head_dim/8 strongest |query| channels with the official "
        "compensating scale sqrt(d*sum|q_r|/sum|q|); top-k keys per head are "
        "kept and re-ranked by the full dot product (stage 2)."
    )
    source = "Ribar et al. 2024, ICML -- github.com/graphcore-research/sparq-gpt-fast"

    def __init__(self, compression_ratio: float = 8.0):
        # official SparQArgs: rk = RKForCompressionRatio(ratio=8) -> r = head_dim/8
        self.compression_ratio = compression_ratio

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s = ctx.seq_len
        q = ctx.queries[:, -1, :].astype(np.float64)            # (H, d)
        head_dim = max(q.shape[-1], 1)
        r = max(1, int(round(head_dim / self.compression_ratio)))

        per_head = np.zeros((ctx.num_heads, s), dtype=bool)
        partial = np.zeros((ctx.num_heads, s), dtype=np.float64)
        for h in range(ctx.num_heads):
            qh = q[h]
            i1 = np.argsort(-np.abs(qh))[:r]                    # official top-r |q|
            logits = ctx.keys[h][:, i1] @ qh[i1]                # partial dots
            # official compensating scale: sqrt(d * sum|q_top| / sum|q|),
            # applied as _scaled_softmax(x, scale) = softmax(x / scale)
            scale = math.sqrt(head_dim * np.abs(qh[i1]).sum()
                              / max(np.abs(qh).sum(), 1e-12))
            logits = logits / max(scale, 1e-12)
            # causal for the final query: no future positions to rank
            logits[s:] = -np.inf
            mx = logits.max()
            p = np.exp(logits - mx)
            partial[h] = p / p.sum()                            # s_hat (softmax)
            per_head[h] = self._topk_mask(partial[h].copy(), ctx.budget)

        # stage-2 re-rank of the union by the FULL query dot product
        full_logits = ctx.keys @ q[:, :, None]
        full_logits = full_logits[:, :, 0]                      # (H, S)
        votes = per_head.sum(axis=0)
        token_scores = votes.astype(float) * 1e6 + full_logits.max(axis=0)
        union = per_head.any(axis=0)
        token_scores[~union] = -np.inf
        keep_mask = self._topk_mask(token_scores, ctx.budget)
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={"channels_used": r, "head_dim": head_dim,
                  "ratio": self.compression_ratio},
        )
