"""Diagnostic controls synced with the latest ``myTest`` best practices.

The main Future-KL protocol removes prompt tokens physically.  As a complementary
control, the neutral mean-embedding intervention replaces a token's input
embedding with the in-distribution mean embedding of the prompt, keeping the
sequence length and original RoPE positions.  This separates semantic removal
from the intermediate-layer norm shift of zeroing an embedding, mirroring
``runNeutralEmbeddingControlAudit`` in ``myTest``
(commit ``1c4bef1af682007fe35a75d95a5c4cee278b912c``).

The control is diagnostic only; it does not change protocol-v2 measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from .kv_cache import KVCache
from .oracle import divergence_rows, oracle_importance, reference_rows


@dataclass
class MeanEmbeddingControlResult:
    imp: np.ndarray          # [N] float64, zero for sink positions
    diffs: np.ndarray        # [N, m_eff] float32
    start_index: int         # first non-sink position evaluated
    m_eff: int


@torch.no_grad()
def cached_rows_embeds(
    model, embeddings: torch.Tensor, positions: Optional[torch.Tensor], steps: int,
) -> torch.Tensor:
    """Score target rows from a fresh prefill using input embeddings and a cache."""
    length = embeddings.size(1)
    prefix = length - steps + 1
    if steps < 1 or prefix < 1:
        raise ValueError("a nonempty prompt and at least one target are required")
    cache = KVCache(model.n_layers, window_size=length)
    first = model(
        inputs_embeds=embeddings[:, :prefix], cache=cache, keep_last=1,
        position_ids=None if positions is None else positions[:, :prefix],
    )["logits"]
    if steps == 1:
        return first
    tail = model(
        inputs_embeds=embeddings[:, prefix:], cache=cache,
        position_ids=None if positions is None else positions[:, prefix:],
    )["logits"]
    return torch.cat((first, tail), dim=1)


@torch.no_grad()
def mean_embedding_control(
    model,
    ids: torch.Tensor,
    y: torch.Tensor,
    m_eff: int,
    sink: int = 4,
    batch_units: int = 16,
    metric: str = "kl",
    progress: Optional[Callable[[int, int], None]] = None,
) -> MeanEmbeddingControlResult:
    """KL sensitivity after replacing each non-sink prompt embedding by the prompt mean.

    ``ids`` and ``y`` follow the ``oracle_importance`` contract: ``y[:, :m_eff]`` is
    the reference teacher-forced continuation.  Models with Gemma4-style
    per-layer embeddings (PLE) need the original token ids for every layer, so
    this embedding-space control is not defined for them and raises
    ``NotImplementedError``.
    """
    N = ids.shape[1]
    m = y.shape[1]
    m_eff = int(m_eff)
    if not 1 <= m_eff <= m or N < 2 or batch_units <= 0:
        raise ValueError("invalid horizon, prompt length or batch size")
    if int(sink) < 0:
        raise ValueError("sink must be non-negative")
    if int(getattr(model, "ple_width", 0) or 0) > 0:
        raise NotImplementedError("mean-embedding control is not defined for per-layer-embedding models")
    embed = getattr(model, "_embed", None)
    if embed is None:
        raise TypeError("model must expose _embed(input_ids) for the embedding control")

    p_ref, _ = reference_rows(model, ids, y[:, :m_eff], m_eff)
    embeds = embed(ids)                                    # [1, N, D]
    mean_emb = embeds.mean(dim=1, keepdim=True)            # [1, 1, D]
    tail = embed(y[:, : m_eff - 1]) if m_eff > 1 else None
    diffs = np.zeros((N, m_eff), dtype=np.float32)
    start = min(max(int(sink), 0), N)
    indices = list(range(start, N))
    positions = torch.arange(N + m_eff - 1, device=ids.device, dtype=torch.long)[None]
    for b0 in range(0, len(indices), batch_units):
        units = indices[b0:b0 + batch_units]
        batch = len(units)
        prompt = embeds.expand(batch, -1, -1).clone()
        for row, index in enumerate(units):
            prompt[row, index] = mean_emb[0, 0]
        inputs = torch.cat([prompt, tail.expand(batch, -1, -1)], dim=1) if tail is not None else prompt
        logp = torch.log_softmax(
            cached_rows_embeds(model, inputs, positions.expand(batch, -1), m_eff).float(), dim=-1,
        )
        diffs[units, :] = divergence_rows(p_ref, logp, metric).cpu().numpy()
        if progress is not None:
            progress(min(len(indices), b0 + batch_units), len(indices))
    if not np.isfinite(diffs).all():
        raise FloatingPointError("non-finite mean-embedding control divergence")
    return MeanEmbeddingControlResult(
        imp=diffs.astype(np.float64).sum(axis=1), diffs=diffs, start_index=start, m_eff=m_eff,
    )


@torch.no_grad()
def neutral_embedding_audit(
    model,
    ids: torch.Tensor,
    y: torch.Tensor,
    m_eff: int,
    sink: int = 4,
    batch_units: int = 16,
    metric: str = "kl",
    oracle_imp: Optional[np.ndarray] = None,
) -> dict:
    """Compare remove-gap importance with the neutral mean-embedding control.

    Returns the Spearman correlation and sum ratio over non-sink tokens, plus the
    raw control scores, mirroring myTest's ``neutralEmbControl`` fields.
    """
    control = mean_embedding_control(
        model, ids, y, m_eff, sink=sink, batch_units=batch_units, metric=metric,
    )
    if oracle_imp is None:
        oracle_imp = oracle_importance(
            model, ids, y, m_eff, mode="remove_gap", metric=metric, batch_units=batch_units,
        ).imp
    oracle = np.asarray(oracle_imp, dtype=np.float64)
    if oracle.shape != control.imp.shape:
        raise ValueError("oracle importance and control scores must have the same shape")
    sl = slice(control.start_index, ids.shape[1])
    from scipy.stats import spearmanr

    rho = spearmanr(oracle[sl], control.imp[sl]).statistic if oracle[sl].size >= 3 else np.nan
    rho = float(rho) if np.isfinite(rho) else None
    sum_control = float(control.imp[sl].sum())
    sum_oracle = float(oracle[sl].sum())
    return {
        "spearman_remove_vs_mean_emb": rho,
        "sum_ratio_mean_to_remove": sum_control / max(1e-9, sum_oracle),
        "non_sink_count": int(oracle[sl].size),
        "control": control,
    }
