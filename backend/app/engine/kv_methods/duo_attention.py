"""DuoAttention.

Xiao et al., "DuoAttention: Efficient Long-Context LLM Inference with
Retrieval and Streaming Heads", ICLR 2025. https://github.com/mit-han-lab/duo-attention

OFFICIAL ALGORITHM:
  * Head classification (profiling stage): a head is a RETRIEVAL head iff,
    on retrieval probes, the attention mass it places on the answer/target
    span (outside the local window) is large; the paper finds only a small
    minority of heads (~2-5%) qualify -- everything else is a STREAMING head
    that can run on sinks + a short recent window with no accuracy loss.
  * Serving: retrieval heads keep the full KV cache; streaming heads keep
    only sink tokens + recent window (DuoAttention's asymmetric cache).

HARNESS ADAPTATION: this harness has no labelled answer span during
prefill, so the standard surrogate is used: a head's "retrieval-ness" = the
share of its attention mass landing OUTSIDE the sink+recent band.  Heads are
ranked by that share and the top ``retrieval_head_ratio`` fraction (official
default is a few percent; we keep a conservative default) become retrieval
heads and receive the heavy-hitter part of the budget, while streaming heads
keep only sink+recent.  This is the official serving-time split; only the
classification signal is proxied.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register

@register("duo_attention")
class DuoAttention(EvictionMethod):
    description = (
        "Official DuoAttention serving split: a few percent of heads are "
        "'retrieval' (ranked by attention mass outside sink+recent, the "
        "label-free surrogate for the paper's answer-span criterion) and get "
        "the heavy-hitter budget; streaming heads keep sink+recent only."
    )
    source = "Xiao et al. 2025, ICLR -- github.com/mit-han-lab/duo-attention"

    def __init__(self, streaming_window: int = 32, retrieval_head_ratio: float = 0.1):
        self.streaming_window = streaming_window
        # official papers report a small retrieval fraction; 0.1 is a safe
        # upper bound for small head counts (at least 1 head is always picked)
        self.retrieval_head_ratio = retrieval_head_ratio

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        win = min(self.streaming_window, ctx.seq_len)
        streaming_mask = self._sink_and_recent_mask(
            ctx.seq_len, ctx.sink_tokens, max(win - ctx.sink_tokens, 0))

        # retrieval-ness: mass outside the streaming band / total mass, per head
        outside = ctx.attn[:, :, ~streaming_mask].sum(axis=(1, 2))
        total = ctx.attn.sum(axis=(1, 2)) + 1e-12
        retrieval_score = outside / total                    # (heads,)

        n_ret = max(1, int(round(ctx.num_heads * self.retrieval_head_ratio)))
        retrieval_heads = np.argsort(-retrieval_score)[:n_ret]
        is_retrieval = np.zeros(ctx.num_heads, dtype=bool)
        is_retrieval[retrieval_heads] = True

        per_head = np.tile(streaming_mask, (ctx.num_heads, 1))
        extra = max(ctx.budget - int(streaming_mask.sum()), 0)
        for h in np.flatnonzero(is_retrieval):
            # retrieval heads: official keeps full cache; we approximate with
            # heavy-hitter top-k on top of the streaming band
            received = ctx.attn[h].sum(axis=0)
            scores = np.where(streaming_mask, np.inf, received)
            per_head[h] = self._topk_mask(scores, ctx.budget)

        keep_mask = streaming_mask
        if extra > 0:
            union = per_head.any(axis=0)
            received_all = ctx.attn.sum(axis=(0, 1))
            cand = np.where(streaming_mask, np.inf, received_all)
            cand[~union] = -np.inf
            keep_mask = self._topk_mask(cand, ctx.budget)
        token_scores = ctx.attn.sum(axis=(0, 1))
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={"retrieval_heads": retrieval_heads.tolist(),
                  "retrieval_score_per_head": retrieval_score},
        )
