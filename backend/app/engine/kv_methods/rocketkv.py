"""RocketKV.

Behnam et al., "RocketKV: Accelerating Long-Context LLM Inference via
Two-Stage KV Cache Compression", ICML 2025. https://github.com/NVlabs/RocketKV

OFFICIAL PIPELINE (README): two consecutive stages --
  Stage 1 (coarse-grain PERMANENT eviction): official SnapKV scoring
    (observation-window attention, avg-pool kernel 5, per-head top-k),
    shrinking the cache to ``evict_ratio``-wise candidates.
  Stage 2 (fine-grain dynamic top-k sparse attention): approximates the
    attention scores on the SURVIVING candidates using BOTH
      * head-dimensionality reduction  (SparQ-style partial-channel logits,
        r strongest |query| channels), and
      * sequence-dimensionality reduction (Quest-style page (min,max)
        envelope upper bounds),
    then attends to the final top-k.  The repo adapts code from SnapKV, Quest
    and SparQ. The combination below is a heuristic.

HARNESS ADAPTATION: stage 1 keeps ``stage1_ratio * budget`` candidates via
the shared SnapKV scorer; stage 2 re-ranks those candidates with
SparQ partial-channel scores and Quest page upper bounds (per head, summed
z-score-free: both are already logit-scale) and trims to ``ctx.budget``.
"""

from __future__ import annotations

import math

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register
from .quest import page_bounds
from .snapkv import observation_window_attention

@register("rocketkv")
class RocketKV(EvictionMethod):
    description = (
        "RocketKV proxy: SnapKV coarse eviction to "
        "stage1_ratio*budget candidates, then Quest (page envelopes) + SparQ "
        "(partial channels) hybrid re-rank down to the final budget."
    )
    source = "Behnam et al. 2025, ICML -- github.com/NVlabs/RocketKV"

    def __init__(self, stage1_ratio: float = 2.0, page_size: int = 16,
                 channel_ratio: float = 8.0, pool_kernel: int = 5):
        self.stage1_ratio = stage1_ratio
        self.page_size = page_size
        self.channel_ratio = channel_ratio      # official SparQ ratio=8
        self.pool_kernel = pool_kernel

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s = ctx.seq_len
        # ---- Stage 1: official SnapKV coarse eviction ----------------------
        scores, w = observation_window_attention(ctx, self.pool_kernel, "avg")
        stage1_k = min(max(ctx.capacity, round(self.stage1_ratio * ctx.capacity)), s)
        window_mask = np.zeros(s, dtype=bool)
        window_mask[s - w:] = True
        c1 = np.where(window_mask, np.inf, scores.max(axis=0))
        stage1_mask = self._topk_mask(c1, stage1_k)

        # ---- Stage 2: hybrid Quest + SparQ fine re-rank on candidates ------
        q = ctx.queries[:, -1, :].astype(np.float64)      # (H, d)
        d = max(q.shape[-1], 1)
        r = max(1, int(round(d / self.channel_ratio)))
        page = max(int(self.page_size), 1)
        idx = np.flatnonzero(stage1_mask)
        fine = np.zeros(s, dtype=np.float64)
        if idx.size:
            ks = ctx.keys[:, idx, :].astype(np.float64)   # (H, c, d)
            per_head = np.zeros((ctx.num_heads, idx.size), dtype=np.float64)
            for h in range(ctx.num_heads):
                qh = q[h]
                i1 = np.argsort(-np.abs(qh))[:r]
                partial = ks[h][:, i1] @ qh[i1]           # SparQ head-reduction
                scale = math.sqrt(d * np.abs(qh[i1]).sum() / max(np.abs(qh).sum(), 1e-12))
                scale = max(scale, 1e-12)
                # Quest sequence-reduction: page upper bounds over candidates
                ub = page_bounds(ks[h], qh, page)
                page_of = np.arange(idx.size) // page
                per_head[h] = partial / scale + ub[page_of]   # hybrid score
            fine[idx] = per_head.max(axis=0)
            fine[~stage1_mask] = fine[idx].min() - 1.0
        keep_mask = self._topk_mask(np.where(window_mask, np.inf, fine), ctx.capacity)
        return SelectionResult(
            keep_mask=keep_mask,
            scores=fine,
            info={"stage1_kept": int(stage1_mask.sum()), "stage1_ratio": self.stage1_ratio,
                  "channels_used": r, "page_size": page},
        )
