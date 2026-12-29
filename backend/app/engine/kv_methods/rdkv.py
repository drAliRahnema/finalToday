"""RDKV -- Rate-Distortion bit allocation for joint eviction and quantization.

Zhang, Guo, Benini, Li, "RDKV: Rate-Distortion Bit Allocation for Joint
Eviction and Quantization of the KV Cache", arXiv:2605.08317 (2026).
Paper text fetched from arxiv.org/html/2605.08317v1 on 2026-10-31.

OFFICIAL ALGORITHM (Sec. 3, per layer-HEAD, once after prefill):
  Stage 1 -- distortion weights derived from the attention computation:
    * V-cache TOKEN weight (Eq. 2):   w_t = sum_tau a_{tau,t}
      (total attention the token RECEIVES in that head -- the same cumulative
      attention used by H2O, but entering the rate-distortion objective as a
      magnitude, not just a rank).
    * K-cache CHANNEL weight (Prop. 3.2 / Eq. 4, = ThinK):
      w_c = ||Q[:, c]||_2 * ||K[:, c]||_2 / sqrt(d)
      (spectral norm of the rank-one logit deviation when channel c is zeroed;
      needs the real per-head Q and K column norms).
  Stage 2 -- token bit allocation: reverse water-filling (Thm. 3.3)
    b_t* = [log2(ln2 * w_t * sigma_t / lambda)]_+ over B = {16,8,4,2,0};
    units with w_t*sigma_t below the water level get b=0 == EVICTED; the
    budget B is the only knob (no separate keep/quant split).
  Stage 3 -- channel bit allocation with the same rule on w_c, applied to the
    KEPT tokens' K cache only.

HARNESS ADAPTATION: assume equal token scales and binary retention. Select
by received attention independently per head. The K-channel statistic is
only a threshold diagnostic, not bit allocation or measured storage.
"""
from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("rdkv")
class RDKV(EvictionMethod):
    description = (
        "RDKV binary proxy: per-head top-k received attention, no variable "
        "precision or water-filling. Channel statistics are diagnostic only."
    )
    source = ("Zhang et al. 2026, arXiv:2605.08317 -- 'RDKV: Rate-Distortion "
              "Bit Allocation for Joint Eviction and Quantization of the KV Cache'")

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        w_t = ctx.attn.sum(axis=1, dtype=np.float64)
        w_t_n = w_t / (w_t.max(axis=1, keepdims=True) + 1e-12)
        per_head = np.stack([self._topk_mask(row, ctx.capacity) for row in w_t])
        keep_mask = self._project_heads(ctx, per_head, w_t_n.max(axis=0), ctx.protected(sink=0))

        # Reduce over positions, not heads: each head has D channel weights.
        qn = np.linalg.norm(ctx.queries, axis=1)
        kn = np.linalg.norm(ctx.keys, axis=1)
        weights = qn * kn / np.sqrt(ctx.head_dim)
        scaled = weights * kn / (kn.mean(axis=1, keepdims=True) + 1e-12)
        threshold = np.quantile(scaled, 1.0 - ctx.capacity / ctx.seq_len, axis=1, keepdims=True)
        alive = (scaled >= threshold) & (scaled > 0) & (ctx.capacity > 0)
        chan_bits_mean = round(float(alive.mean()) * 16.0, 2)

        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            # official token importance = total received attention (Eq. 2), head-mean
            scores=w_t.mean(axis=0),
            info={"k_channel_bits_mean": chan_bits_mean,
                  "head_kept_min": int(per_head.sum(axis=1).min()),
                  "head_kept_max": int(per_head.sum(axis=1).max())},
        )
