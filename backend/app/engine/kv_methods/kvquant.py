"""KVQuant (approximate eviction proxy — official dense-and-sparse mask).

Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference with
KV Cache Quantization", NeurIPS 2024. Official code:
github.com/squeezeailab/kvquant (clone /tmp/kvrefs/kvquant @57a2383).

OFFICIAL MECHANISMS (verified line-by-line in the clone):
  * ``benchmarking/kvquant/simquant_module_quantizer.py`` SimQuant.quantize()
    with ``include_sparse=True`` / ``cap_outliers=True`` and
    ``sparsity_threshold=0.99`` (default of ``load_lookup_table`` in
    ``deployment/kvquant/modelutils.py`` -- the paper's "1% dense-and-sparse"):
        t     = 1 - (1 - sparsity_threshold)/2                  # 0.995
        upper = percentile(tokens, 100*t)    (per channel)
        lower = percentile(tokens, 100*(1-t))
        zero_point, distance = (upper+lower)/2, (upper-lower)/2
        normalize, cap interim outliers (top/bottom by |.|), replace them
        by the column median, take trimmed min/max as the FINAL
        zero_point/distance, and the sparse mask is |(x-zp)/d| > 1.
    The dense part is then quantised by a calibrated non-uniform LUT (nuq);
    masked entries live in a separate fp16 sparse structure.
  * Patched ``deployment/transformers/.../modeling_llama.py``: keys are packed
    PRE-RoPE (``k_proj`` output; RoPE re-applied on the query side) and the
    first ``first_few_fp16`` tokens (attention sinks) are kept verbatim fp16.

OFFICIAL DEFAULTS used here: sparsity_threshold=0.99, sinks = first 4 tokens.

HARNESS ADAPTATION (documented proxy): LayerContext exposes only POST-RoPE
keys, so the column mask is computed on post-RoPE columns instead of the
official pre-RoPE ones, and the INTERIM trim is applied per channel via the
|.|>1 criterion (the official calibration code caps per token-row across the
feature axis; the FINAL sparse-mask formula -- |normalised excess| > 1
against the trimmed per-channel range -- is reproduced exactly).  KVQuant
itself keeps every token (it compresses precision, not length); the proxy
maps "where full precision is mandatory" onto a token keep-set: the
attention-sink tokens plus the positions with the largest summed sparse
severity ``sum_channels max(|(x-zp)/d| - 1, 0)``.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


@register("kvquant")
class KVQuant(EvictionMethod):
    description = (
        "KVQuant proxy (99.5/0.5 per-channel percentile "
        "thresholds, trimmed-range renormalisation, |x|>1 -> sparse fp16; "
        "sparsity 0.99) per (head, channel); token score = summed sparse "
        "severity; reserve up to four sink positions, no precision change."
    )
    source = (
        "Hooper et al. 2024, NeurIPS -- github.com/squeezeailab/kvquant "
        "(final sparse-mask formula exact from SimQuant.quantize; interim "
        "trim and post-RoPE columns documented -- KVQuant is a quantizer)"
    )

    def __init__(self, sparsity_threshold: float = 0.99, sink_keep: int = 4):
        # official load_lookup_table default: sparsity_threshold=0.99
        if not 0.5 <= sparsity_threshold < 1.0:
            raise ValueError("sparsity_threshold must be in [0.5, 1)")
        self.sparsity_threshold = float(sparsity_threshold)
        # attention-sink tokens kept fp16 (paper keeps first 4)
        self.sink_keep = max(0, int(sink_keep))

    def _sparse_severity(self, ctx: LayerContext) -> np.ndarray:
        """Two-pass official dense-and-sparse mask summed over (head, channel).

        Pass 1: per-column percentile thresholds -> provisional outliers
        (normalised |.| > 1).  Trim: replace them by the column median and set
        the FINAL range to the trimmed (min, max).  Pass 2: renormalise the
        FULL data -> final sparse mask |.| > 1.  Per-position severity =
        sum over (head, channel) of the excess (ratio - 1)_+ ; positions with
        many/severe sparse entries are where the fp16 budget must go first.
        """
        x = ctx.keys.astype(np.float64)                        # (H, L, D)
        t = 1.0 - (1.0 - self.sparsity_threshold) / 2.0
        # One percentile call for both symmetric thresholds (same axes as two calls).
        both = np.percentile(x, [100.0 * (1.0 - t), 100.0 * t], axis=1, keepdims=True)
        lower, upper = both[0], both[1]
        zp = (upper + lower) / 2.0
        d = np.maximum((upper - lower) / 2.0, 1e-8)
        prov = np.abs(x - zp) / d > 1.0                        # (H,L,D) mask
        med = np.median(x, axis=1, keepdims=True)              # (H,1,D) per col
        trimmed = np.where(prov, med, x)
        upper2 = trimmed.max(axis=1, keepdims=True)
        lower2 = trimmed.min(axis=1, keepdims=True)
        zp2 = (upper2 + lower2) / 2.0
        d2 = np.maximum((upper2 - lower2) / 2.0, 1e-8)
        ratio = np.abs(x - zp2) / d2                           # (H, L, D)
        excess = np.maximum(ratio - 1.0, 0.0)                  # 0 -> dense part
        return excess.sum(axis=(0, 2)).astype(np.float32)      # (L,)

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores = self._sparse_severity(ctx)

        sink_keep = min(self.sink_keep, ctx.capacity, max(ctx.sink_tokens, 0))
        sink_mask = np.zeros(ctx.seq_len, dtype=bool)
        sink_mask[:sink_keep] = True

        remaining = max(ctx.budget - int(sink_mask.sum()), 0)
        s = scores.copy()
        s[sink_mask] = -np.inf
        keep_mask = sink_mask | self._topk_mask(s, remaining)

        n_sparse = int((scores > 0).sum())
        return SelectionResult(
            keep_mask=keep_mask, scores=scores,
            info={"sparsity_threshold": self.sparsity_threshold,
                  "sink_keep": sink_keep,
                  "sparse_positions": n_sparse,
                  "sparse_fraction": round(n_sparse / ctx.seq_len, 4)},
        )
