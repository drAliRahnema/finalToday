"""KIVI (approximate eviction proxy).

Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
ICML 2024. https://github.com/jy-yuan/KIVI

KIVI is a *quantizer*, not an evictor: it keeps the whole cache but at 2bit,
using an asymmetric scheme -- keys quantized per-channel, values per-token --
and keeps only the most recent ``residual_length`` tokens in full (fp16)
precision.  No token is ever dropped by importance.

In this harness every method must return exactly ``budget`` *kept* tokens, so
KIVI is projected onto that interface as an **approximate eviction proxy**:
the ``budget`` slots are treated as KIVI's *full-precision* budget, and we
allocate full precision exactly where KIVI would need it most --

  * the trailing residual window (KIVI always keeps the recent tokens fp16), and
  * the tokens whose **key** vectors are hardest to reconstruct at low
    precision.  We simulate KIVI's actual per-channel (key) 2-bit uniform
    quantizer (``_quant_error_uniform``) and use each token's squared
    reconstruction error -- weighted by the attention that token receives --
    as the importance signal.  A token that is both hard to quantize AND
    heavily attended to is the worst candidate for precision loss, so it is the
    first a limited full-precision budget should protect.

The per-channel key reconstruction error matches the official ``jy-yuan/KIVI``
``AsymGroupedQuantizerByChannel`` EXACTLY (models/utils_quant.py, clone
jy-yuan/KIVI@876b4d2 verified 2026-10-31): the official computes
``max/min(dim=-2)`` -> ONE asymmetric min/max scale per channel shared across
``seq_len``; ``_quant_error_uniform(..., axis=0)`` below computes the same
per-column min/max over the position axis, and min/max along positions is
per-column regardless of how the column axis is chunked, so ``channel_group``
is decorative for the KEY axis (kept for parity with the official
``group_size`` argument, default 64).  Official eval defaults: ``k_bits =
v_bits = 2``, ``group_size = 64``, plus ``residual_length`` recent fp16 tokens
(README config example).  The *value* (per-token) axis is not reconstructed
here because ``LayerContext`` carries only a key proxy and no separate V
tensor; only the per-channel **key** axis is modelled -- the axis KIVI
quantizes along channels.  Everything not kept would sit in KIVI's
low-precision (2bit) tail.  Swap ``select_keep_mask`` for a genuine 2-bit
KIVI pass if you have the real package installed -- the rest of the pipeline
is unchanged.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register


def _quant_error_uniform(x: np.ndarray, bits: int, axis: int) -> np.ndarray:
    """Per-element squared error of a uniform min/max quantizer grouped along
    ``axis`` (matching KIVI's "group elements and quantize" description).
    Returns an array the same shape as ``x``."""
    levels = 2 ** bits
    lo = x.min(axis=axis, keepdims=True)
    hi = x.max(axis=axis, keepdims=True)
    scale = np.where(hi > lo, (hi - lo) / (levels - 1), 1.0)
    q = np.round((x - lo) / scale) * scale + lo
    return (x - q) ** 2


@register("kivi")
class KIVI(EvictionMethod):
    description = (
        "Approximate KIVI eviction proxy: treats the token budget as the "
        "full-precision budget and keeps the recent residual window plus the "
        "tokens whose per-channel 2-bit key reconstruction error (x attention "
        "received) is largest -- the entries KIVI protects with its "
        "per-channel/key, per-token/value 2bit scheme."
    )
    source = (
        "Liu et al. 2024, ICML -- github.com/jy-yuan/KIVI "
        "(APPROXIMATE eviction proxy -- KIVI is a quantizer, see docstring)"
    )

    def __init__(self, bits: int = 2, residual_window: int = 16,
                 channel_group: int = 64):
        # official defaults: k_bits = v_bits = 2, group_size = 64
        self.bits = max(1, int(bits))
        # KIVI's residual_length: trailing tokens always kept in full precision
        self.residual_window = max(0, int(residual_window))
        # group size along head_dim for the per-channel key quantizer
        self.channel_group = max(1, int(channel_group))

    def _key_quant_error(self, ctx: LayerContext) -> np.ndarray:
        """Per-position full-precision need from KIVI's per-channel key
        quantization: one min/max range per (head, channel-group) over ALL
        positions, then each token's squared 2-bit error summed over channels."""
        seq_len = ctx.seq_len
        key_err = np.zeros(seq_len)
        for h in range(ctx.num_heads):
            k = ctx.keys[h]  # (seq_len, head_dim)
            for c0 in range(0, k.shape[1], self.channel_group):
                c1 = min(c0 + self.channel_group, k.shape[1])
                err = _quant_error_uniform(
                    k[:, c0:c1], self.bits, axis=0)  # group over positions
                key_err += err.sum(axis=1)
        key_err /= ctx.num_heads
        return key_err / (key_err.max() + 1e-8)

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        key_err = self._key_quant_error(ctx)
        received = ctx.attn.sum(axis=(0, 1))  # (seq_len,)
        scores = received * key_err

        # Budget guard: the full-precision residual window must not exceed the
        # token budget, otherwise KIVI would silently keep MORE tokens than
        # every budget-exact method and the comparison is apples-to-oranges.
        # Capping at ``ctx.budget`` makes KIVI a budget-fair competitor in the
        # small-budget regime (residual-only) while leaving large-budget runs
        # -- where KIVI's full score-based selection actually has room to
        # act -- completely unchanged.
        rec = min(self.residual_window, max(0, int(ctx.budget)), ctx.seq_len)
        residual_mask = self._sink_and_recent_mask(
            ctx.seq_len, sink=0, recent=rec)

        remaining = max(ctx.budget - int(residual_mask.sum()), 0)
        s = scores.copy()
        s[residual_mask] = -np.inf
        keep_mask = residual_mask | self._topk_mask(s, remaining)

        return SelectionResult(
            keep_mask=keep_mask, scores=scores,
            info={"residual_window": rec,
                  "mean_key_quant_error": float(key_err.mean())},
        )