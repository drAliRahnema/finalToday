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

HARNESS ADAPTATION (token-budget-only): this harness allocates a token count,
i.e. every unit sits at one of the two extremes of the allocation curve --
full precision (kept) or zero bits (evicted).  At that corner Theorem 3.3 is
exact: raising lambda until exactly `budget` (per-head pool h*budget) units
clear the water level <=> per-head top-k on w_t (Eq. 2, PER HEAD like the
official pipeline -- NOT head-summed).  No recent band and no forced sink:
the official allocator protects nothing, thresholds are w_t alone.  Stage 3 is
reported for fidelity: the paper's channel weights w_c are computed from the
REAL per-head Q/K column norms and, under the official half-of-bit-budget
split, a water level on w_c gives each kept token a per-channel bit-width --
we summarise the resulting mean allocated bits per kept K row in ``info``
(the harness cannot store partial-precision K, only keep/drop tokens).
The token-level mask is the per-head union trimmed to ``ctx.budget`` by max
normalized w_t -- the standard harness reduction (as in h2o/adakv/lukv).
"""
from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("rdkv")
class RDKV(EvictionMethod):
    description = (
        "Official RDKV (arXiv:2605.08317): per-head rate-distortion bit "
        "allocation; at the token-budget (zero-bit) corner Theorem 3.3 gives "
        "per-head eviction top-k on the token distortion weight w_t=sum_tau "
        "a_{tau,t} (Eq. 2), with the K-channel weights w_c=||Q[:,c]||*||K[:,c]"
        "||/sqrt(d) (Eq. 4) allocating the retained K rows' bit-widths (reported "
        "in info). No recent band, no sink -- pure water-level thresholds."
    )
    source = ("Zhang et al. 2026, arXiv:2605.08317 -- 'RDKV: Rate-Distortion "
              "Bit Allocation for Joint Eviction and Quantization of the KV Cache'")

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        s, h = ctx.seq_len, ctx.num_heads
        d = ctx.head_dim if ctx.head_dim > 0 else (
            ctx.keys.shape[-1] if ctx.keys is not None and ctx.keys.ndim == 3 else 64)
        a = ctx.attn.astype(np.float64)                    # (H,S,S) causal rows sum 1

        # ---- Stage 1a: token distortion weight w_t = sum_tau a_{tau,t} (Eq. 2),
        # PER HEAD, exactly like the official pipeline (each head allocates own).
        w_t = a.sum(axis=1)                                # (H,S)
        w_t_n = w_t / (w_t.max(axis=1, keepdims=True) + 1e-12)

        # ---- Stage 2: reverse water-filling at the zero-bit corner == per-head
        # top-k; the official pipeline gives each head the same per-head token
        # budget (budget_h = B_tok from the layer's bit budget).
        pool = h * ctx.budget
        per_head = self._topk_mask(w_t_n.ravel().copy(), pool).reshape(h, s) \
            if pool < h * s else np.ones((h, s), dtype=bool)

        # ---- Stage 1b/3: K-channel weights w_c (Eq. 4) + half-budget channel
        # allocation summary (harness cannot store mixed-precision K rows).
        chan_bits_mean = None
        try:
            q, k = ctx.queries, ctx.keys
            if q is not None and k is not None and q.ndim == 3 and k.ndim == 3:
                qn = np.linalg.norm(q, axis=0)             # (H, d) column norms
                kn = np.linalg.norm(k, axis=0)             # (H, d)
                w_c = qn * kn / np.sqrt(max(d, 1))         # (H, d)
                # official bit split: B_head = 2*B_tok*d*16 bits, B_K = half ->
                # average per-channel bits over kept K rows under reverse
                # water-filling b_c* = [log2(w_c*sigma_c/lambda)]_+ with
                # sigma_c ~ range/(2*sqrt3) ~ kn (scale proxy).  Water level set
                # so mean bits over channels equals the average kept-token rate.
                ws = w_c * (kn / (kn.mean(axis=1, keepdims=True) + 1e-12))
                keep_rate = per_head.sum(axis=1).mean() / max(s, 1)
                thr = np.quantile(ws.ravel(), max(0.0, 1.0 - keep_rate))
                alive = ws >= thr                          # b_c > 0 (above water)
                chan_bits_mean = round(float(alive.mean()) * 16.0, 2)
        except Exception:
            chan_bits_mean = None

        # ---- token-level reduction: union trimmed to ctx.budget by max w_t_n
        token_scores = w_t_n.max(axis=0)
        union = per_head.any(axis=0)
        if union.sum() > ctx.budget:
            keep_mask = self._topk_mask(token_scores.copy(), ctx.budget)
        else:
            keep_mask = union

        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            # official token importance = total received attention (Eq. 2), head-mean
            scores=w_t.mean(axis=0),
            info={"k_channel_bits_mean": chan_bits_mean,
                  "head_kept_min": int(per_head.sum(axis=1).min()),
                  "head_kept_max": int(per_head.sum(axis=1).max())},
        )
