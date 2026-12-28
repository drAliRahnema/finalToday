"""Reference baselines every real method should be compared against."""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("full_kv")
class FullKV(EvictionMethod):
    description = "No eviction: keeps the entire cache. Upper bound on quality / oracle recall."
    source = "n/a (reference)"

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        mask = np.ones(ctx.seq_len, dtype=bool)
        return SelectionResult(keep_mask=mask, scores=np.ones(ctx.seq_len))


@register("random")
class RandomEviction(EvictionMethod):
    description = "Uniform random token retention. Lower-bound sanity check."
    source = "n/a (baseline)"

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores = ctx.rng.random(ctx.seq_len)
        mask = self._topk_mask(scores, ctx.budget)
        return SelectionResult(keep_mask=mask, scores=scores)


@register("streaming_llm")
class StreamingLLM(EvictionMethod):
    description = (
        "Attention-sink + sliding window (the 'sink + last-k' baseline). Keeps the "
        "first `sink_tokens` positions plus the most recent (budget - sink_tokens); "
        "no scoring needed."
    )
    source = "Xiao et al., 'Efficient Streaming Language Models with Attention Sinks', ICLR 2024"

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        recent = max(ctx.budget - ctx.sink_tokens, 0)
        mask = self._sink_and_recent_mask(ctx.seq_len, ctx.sink_tokens, recent)
        return SelectionResult(keep_mask=mask)


@register("last_k")
class LastK(EvictionMethod):
    description = (
        "Pure recency baseline: keep the last `budget` positions (no sink). "
        "The minimal check for 'is any proxy better than just keeping the tail?'"
    )
    source = "n/a (baseline)"

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        k = min(max(ctx.budget, 0), ctx.seq_len)
        mask = np.zeros(ctx.seq_len, dtype=bool)
        if k > 0:
            mask[ctx.seq_len - k:] = True
        return SelectionResult(keep_mask=mask, scores=np.zeros(ctx.seq_len))


@register("first_k")
class FirstK(EvictionMethod):
    description = (
        "Position baseline: keep the first `budget` positions (the sink/prefix "
        "side). Complement of last_k; separately measures sink vs recency effects."
    )
    source = "n/a (baseline)"

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        k = min(max(ctx.budget, 0), ctx.seq_len)
        mask = np.zeros(ctx.seq_len, dtype=bool)
        if k > 0:
            mask[:k] = True
        return SelectionResult(keep_mask=mask, scores=np.zeros(ctx.seq_len))
