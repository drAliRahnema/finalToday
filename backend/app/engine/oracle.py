"""Clean-room implementation of the Future-KL oracle (future token importance).

Definition (thesis section 3.2):

    P = [t_0 .. t_{N-1}]                prompt tokens
    Y = [y_0 .. y_{m-1}]                greedy continuation of the FULL prompt (up to EOS)
    p_k   = p(. | P,        Y_{<k})     reference distribution at future step k
    q_i,k = p(. | P \\ {i},  Y_{<k})     intervened distribution after removing token i

    D[i,k]   = KL(p_k || q_i,k)         (full vocabulary, real logits)
    imp(i)   = sum_{k=0}^{m_eff-1} D[i,k]

The implementation is deliberately independent of HuggingFace attention internals:
models are the small from-scratch modules in `models_scratch.py`; positions are
passed explicitly (no hidden "packed sequence" heuristics), and full-vocab
divergences are accumulated in float64.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence  # noqa: F401

import numpy as np
import torch

from .kv_cache import KVCache


@torch.no_grad()
def cached_rows(model: torch.nn.Module, sequence: torch.Tensor, positions: torch.Tensor | None,
                steps: int) -> torch.Tensor:
    """Score Y from a fresh prefill and cached teacher forcing, never an edited full cache."""
    length = sequence.size(1)
    prefix = length - steps + 1
    if steps < 1 or prefix < 1:
        raise ValueError("a nonempty prompt and at least one target are required")
    cache = KVCache(model.n_layers, window_size=length)
    first = model(sequence[:, :prefix], cache=cache, keep_last=1,
                  position_ids=None if positions is None else positions[:, :prefix])["logits"]
    if steps == 1:
        return first
    # A causal chunk gives all remaining teacher-forced rows in a single pass.
    tail = model(sequence[:, prefix:], cache=cache,
                 position_ids=None if positions is None else positions[:, prefix:])["logits"]
    return torch.cat((first, tail), dim=1)


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate_ref(model, ids: torch.Tensor, m: int, eos_ids: Optional[Sequence[int]] = None):
    """Greedy continuation of the full prompt. Returns (y padded [1, m], m_eff)."""
    eos_ids = set(int(e) for e in (eos_ids or []))  # noqa: C401
    y = model.greedy_generate(ids, m, eos_token_ids=eos_ids)
    if y.shape[1] < m:
        pad = torch.full((1, m - y.shape[1]), ids.new_tensor(0).item(), dtype=ids.dtype, device=ids.device)
        y = torch.cat([y, pad], dim=1)
    m_eff = int(y.shape[1])
    if eos_ids:
        for j, t in enumerate(y[0].tolist()):
            if t in eos_ids:
                m_eff = j + 1
                break
            m_eff = j + 1
    return y[:, :m], m_eff


# ----------------------------------------------------------------------------- divergences
def _log_softmax_fp32(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.float(), dim=-1)


def divergence_rows(p_ref: torch.Tensor, logp_q: torch.Tensor, metric: str = "kl") -> torch.Tensor:
    """Row-wise divergence between reference probabilities and perturbed log-probs.

    p_ref   [m, V] float32 probabilities (rows sum to 1)
    logp_q  [B, m, V] float32 log-probabilities
    Returns [B, m] float32, accumulated in float64.
    """
    logp_ref = torch.log(p_ref.clamp_min(1e-30))
    if metric == "kl":
        d = (p_ref[None] * (logp_ref[None] - logp_q)).sum(-1, dtype=torch.float64)
    elif metric == "reverse_kl":
        p_q = logp_q.exp().clamp_min(1e-30)
        d = (p_q * (logp_q - logp_ref[None])).sum(-1, dtype=torch.float64)
    elif metric == "jsd":
        p_q = logp_q.exp().clamp_min(1e-30)
        m_ = 0.5 * (p_ref[None] + p_q)
        lm = torch.log(m_.clamp_min(1e-30))
        d = 0.5 * ((p_ref[None] * (logp_ref[None] - lm)).sum(-1, dtype=torch.float64)
                   + (p_q * (logp_q - lm)).sum(-1, dtype=torch.float64))
    else:
        raise ValueError(f"unknown metric {metric!r}")
    # Divergences are mathematically non-negative; float32 accumulation can
    # produce tiny negative values (~1e-13) when the two distributions match.
    return d.float().clamp_min(0.0)


# ----------------------------------------------------------------------------- reference rows
@torch.no_grad()
def reference_rows(model, ids: torch.Tensor, y: torch.Tensor, m_eff: Optional[int] = None):
    """Reference distribution rows for steps 0..m-1 (logits on P || Y[:-1]).

    Returns p_ref [m, V] float32 probabilities and logp_ref [m, V] float32.
    """
    N = ids.shape[1]
    m = y.shape[1]
    seq = torch.cat([ids, y[:, : m - 1]], dim=1) if m > 1 else ids
    logits = cached_rows(model, seq, None, m)
    logp = _log_softmax_fp32(logits[0])  # [m, V]
    return logp.exp(), logp


# ----------------------------------------------------------------------------- unit transforms
def _build_removed_batch(ids: torch.Tensor, y: torch.Tensor, units: List[int], compact: bool):
    N = ids.shape[1]
    m = y.shape[1]
    seqs, poss = [], []
    tail = y[:, : m - 1]
    for i in units:
        seq = torch.cat([ids[:, :i], ids[:, i + 1:], tail], dim=1)
        if compact:
            pos = torch.arange(seq.shape[1], device=ids.device, dtype=torch.long)
        else:
            pos = torch.cat([
                torch.arange(0, i, device=ids.device, dtype=torch.long),
                torch.arange(i + 1, N, device=ids.device, dtype=torch.long),
                torch.arange(N, N + m - 1, device=ids.device, dtype=torch.long),
            ])
        seqs.append(seq[0])
        poss.append(pos)
    return torch.stack(seqs, 0), torch.stack(poss, 0)


@torch.no_grad()
def _diffs_remove(model, ids, y, p_ref, m_eff, compact: bool, metric: str, batch_units: int,
                  progress: Optional[Callable[[int, int], None]] = None):
    N = ids.shape[1]
    m = y.shape[1]
    diffs = np.zeros((N, m), dtype=np.float32)
    for b0 in range(0, N, batch_units):
        units = list(range(b0, min(N, b0 + batch_units)))
        seqs, poss = _build_removed_batch(ids, y, units, compact)
        logp = _log_softmax_fp32(cached_rows(model, seqs, poss, m))
        d = divergence_rows(p_ref, logp, metric).cpu().numpy()
        diffs[b0:b0 + len(units)] = d
        if progress is not None:
            progress(min(N, b0 + batch_units), N)
    diffs[:, m_eff:] = 0.0
    return diffs


# ----------------------------------------------------------------------------- main API
@dataclass
class OracleResult:
    imp: np.ndarray        # [N] float64
    diffs: np.ndarray      # [N, m] float32
    y: torch.Tensor        # [1, m]
    m_eff: int
    p_ref: torch.Tensor    # [m, V] float32
    mode: str


# The protocol has a single intervention family: physical token removal.
# `remove_gap` is the canonical thesis definition (remaining tokens keep their
# ORIGINAL RoPE position ids, so the deleted slot leaves a gap).  `remove_compact`
# re-indexes positions contiguously and is kept only as an optional diagnostic
# of the position policy; every experiment uses `remove_gap`.
VALID_MODES = ("remove_gap", "remove_compact")


@torch.no_grad()
def oracle_importance(
    model,
    ids: torch.Tensor,
    y: torch.Tensor,
    m_eff: int,
    mode: str = "remove_gap",
    metric: str = "kl",
    batch_units: int = 16,
    return_p_ref: bool = False,
    progress: Optional[Callable[[int, int], None]] = None,
) -> OracleResult:
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be in {VALID_MODES}, got {mode!r}")
    if not 1 <= m_eff <= y.shape[1] or ids.shape[1] < 2 or batch_units <= 0:
        raise ValueError("invalid horizon, prompt length or batch size")
    valid = y[:, :m_eff]
    p_ref, _ = reference_rows(model, ids, valid, m_eff)
    N = ids.shape[1]
    m = y.shape[1]
    compact = mode == "remove_compact"
    diffs = _diffs_remove(model, ids, valid, p_ref, m_eff, compact=compact, metric=metric,
                         batch_units=batch_units, progress=progress)
    if not np.isfinite(diffs).all():
        raise FloatingPointError("non-finite oracle divergence")
    if m_eff < m:
        diffs = np.pad(diffs, ((0, 0), (0, m - m_eff)))
    imp = diffs.astype(np.float64).sum(axis=1)
    return OracleResult(imp=imp, diffs=diffs, y=y, m_eff=int(m_eff), p_ref=p_ref if return_p_ref else None, mode=mode)


# ----------------------------------------------------------------------------- reference continuation helpers (HF-compatible eos)
def eos_ids_from_hf(model_dir, tokenizer=None) -> List[int]:
    """EOS ids used by the model's generation config (+ tokenizer eos), like HF generate."""
    import json
    from pathlib import Path

    ids = []
    p = Path(model_dir) / "generation_config.json"
    if p.exists():
        g = json.loads(p.read_text())
        e = g.get("eos_token_id")
        if isinstance(e, int):
            ids.append(e)
        elif isinstance(e, list):
            ids.extend(int(x) for x in e)
    if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        ids.append(int(tokenizer.eos_token_id))
    cfg_p = Path(model_dir) / "config.json"
    if cfg_p.exists():
        c = json.loads(cfg_p.read_text())
        e = c.get("eos_token_id")
        if isinstance(e, int):
            ids.append(e)
        elif isinstance(e, list):
            ids.extend(int(x) for x in e)
    return sorted(set(ids))
