"""Harness for the 25 KV-cache policies on the clean-room rasbt-style models.

These are local policy adaptations, including proxies (see docs/policies.md),
not official reproductions. The harness builds the per-layer context from
the clean-room model's REAL prefill attention + post-RoPE Q/K/V, runs every
policy, aggregates the per-layer decisions into one token-level importance
ranking + one keep set per policy (same budget rule as the thesis), and
evaluates everything with the REMOVAL-ONLY protocol:

  * oracle labels: ``remove_gap`` Future-KL (physical deletion, original RoPE
    positions) computed by ``fk.oracle``;
  * method ranking metrics: Spearman / Kendall / Recall@K against the oracle
    importance (sink tokens excluded, same as the thesis);
  * keep-set overlap: Jaccard with the oracle kept set;
  * method damage: the policy's kept prompt tokens remain, every other prompt
    token is PHYSICALLY REMOVED (original RoPE positions kept), and the mean
    per-step KL + delta-NLL of the reference continuation is measured.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

from .kv_methods import available_methods, get_method
from .kv_methods.base import LayerContext
from .kv_cache import KVCache
from .oracle import cached_rows, divergence_rows

SINK = 4
OBSERVATION_WINDOW = 32
METHOD_NAMES = available_methods()  # all 25 registered (20 papers + 4 baselines + mmr)


def k_budget(n: int, frac: float, sink: int = 0) -> int:
    return min(n, max(1, sink, round(frac * n)))


def all_method_names() -> List[str]:
    return list(METHOD_NAMES)


@torch.no_grad()
def capture_layers(model, ids: torch.Tensor):
    """One clean-room prefill forward -> per-layer (attn, queries, keys) as float32 numpy.

    Shapes: attn [H, N, N], queries [H, N, D], keys [H, N, D] (KV heads expanded
    to query heads for GQA, exactly like the model forward).
    """
    cache = KVCache(model.n_layers, window_size=ids.size(1))
    out = model(ids, cache=cache, keep_last=1, return_attn=True, return_qkv=True)
    layers = []
    for li in range(model.n_layers):
        att = out["attn"][li][0].float().cpu().numpy()
        q, k, _v = out["qkv"][li]
        q = q[0].float().cpu().numpy()
        k = k[0].float().cpu().numpy()
        if k.shape[0] != q.shape[0]:
            k = np.repeat(k, q.shape[0] // k.shape[0], axis=0)
        # methods never modify the context arrays; protect shared arrays from writes
        att.setflags(write=False)
        q = q.copy()
        k = k.copy()
        q.setflags(write=False)
        k.setflags(write=False)
        layers.append((att, q, k))
    return layers


def _attn_received(layers) -> np.ndarray:
    N = layers[0][0].shape[-1]
    total = np.zeros(N, dtype=np.float64)
    for att, _q, _k in layers:
        total += att.sum(axis=(0, 1), dtype=np.float64)
    return total


@torch.no_grad()
def run_methods_on_layers(layers, N: int, frac: float, sink: int = SINK,
                          observation_window: int = OBSERVATION_WINDOW,
                          names: Optional[Sequence[str]] = None,
                          progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, dict]:
    """Run every policy on the captured layers; return token scores + keep sets.

    Layers are independent, so their policy calls can run in a small thread pool
    (NumPy/SciPy kernels release the GIL).  Per-layer RNG seeds stay identical to
    the sequential version and aggregation still visits layers in ascending order,
    making masks and accumulated scores bit-for-bit deterministic.
    """
    names = list(names or METHOD_NAMES)
    n_layers = len(layers)
    budget = k_budget(N, frac, sink)
    attn_receive = _attn_received(layers)

    votes = {nm: np.zeros(N, dtype=np.float64) for nm in names}
    score_sum = {nm: np.zeros(N, dtype=np.float64) for nm in names}
    score_cnt = {nm: 0 for nm in names}
    per_layer_kept = {nm: [] for nm in names}
    has_scores = {nm: False for nm in names}

    def run_layer(li: int):
        att, q, k = layers[li]
        H, Sq, _Sk = att.shape
        draft_att = layers[max(0, li // 2)][0]
        layer_results = {}
        for nm in names:
            meth = get_method(nm)
            aux = {"attn_draft": draft_att} if nm == "specattn" else {}
            ctx = LayerContext(
                seq_len=N, num_heads=H, head_dim=int(q.shape[-1]),
                keys=k, queries=q, attn=att, budget=budget,
                sink_tokens=sink, observation_window=observation_window,
                layer_idx=li, num_layers=n_layers,
                rng=np.random.default_rng(1234), aux=aux,
            )
            sel = meth.select_keep_mask(ctx)
            mask = np.asarray(sel.keep_mask, dtype=bool)
            if mask.shape != (N,):
                raise ValueError(f"{nm}: invalid mask shape {mask.shape}")
            k_li = int(mask.sum())
            if sel.scores is not None:
                s = np.asarray(sel.scores, dtype=np.float64).ravel()
                if s.shape != (N,) or not np.isfinite(s).all():
                    raise ValueError(f"{nm}: invalid layer scores")
            else:
                s = None
            layer_results[nm] = (mask, k_li, s)
        return li, layer_results

    requested = os.environ.get("FINAL_TODAY_METHOD_WORKERS", "4")
    try:
        workers = max(1, int(requested))
    except ValueError:
        workers = 4
    workers = min(workers, max(1, os.cpu_count() or 1), max(1, n_layers))
    if workers > 1 and n_layers > 1:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kv-policy") as pool:
            layer_outputs = {}
            for li, layer_results in pool.map(run_layer, range(n_layers)):
                layer_outputs[li] = layer_results
                if progress is not None:
                    progress(len(layer_outputs), n_layers)
    else:
        layer_outputs = {}
        for li in range(n_layers):
            _, layer_results = run_layer(li)
            layer_outputs[li] = layer_results
            if progress is not None:
                progress(li + 1, n_layers)

    for li in range(n_layers):
        for nm in names:
            mask, k_li, s = layer_outputs[li][nm]
            per_layer_kept[nm].append(k_li)
            votes[nm] += mask.astype(np.float64) * float(k_li)
            if s is not None:
                score_sum[nm] += s * float(k_li)
                score_cnt[nm] += k_li
                has_scores[nm] = True

    out: Dict[str, dict] = {}
    for nm in names:
        keep_all = nm == "full_kv" or budget == N
        if keep_all:
            keep = np.arange(N)
            agg = "keep-all reference (full cache)"
        else:
            sink_keep = np.arange(0, min(sink, N))
            rest = np.setdiff1d(np.arange(N), sink_keep, assume_unique=True)
            order = np.lexsort((rest, -attn_receive[rest], -votes[nm][rest]))
            n_rest = max(budget - len(sink_keep), 0)
            keep = np.sort(np.concatenate([sink_keep, rest[order[:n_rest]]]))
            agg = "per-layer real attn+Q/K; global=multi-layer consensus @budget"
        if score_cnt[nm] > 0:
            imp_raw = score_sum[nm] / score_cnt[nm]
        else:
            imp_raw = votes[nm].copy()
        keep_mask = np.zeros(N, dtype=bool)
        keep_mask[keep] = True
        out[nm] = {
            "imp": imp_raw,
            "keep": keep_mask,
            "kept_indices": keep,
            "has_scores": bool(has_scores[nm] and np.std(imp_raw) > 0),
            "budget": int(budget),
            "kept_count": int(len(keep)),
            "per_layer_kept": per_layer_kept[nm],
            "note": agg,
        }
    return out


# --------------------------------------------------------------------------- metrics
def rank_metrics(y: np.ndarray, s: np.ndarray, frac: float, sink: int = SINK) -> dict:
    """Identical to the thesis ``_rank_metrics`` (sink excluded, Recall@K on full N).

    Non-finite scores are replaced by zero before ranking, matching the
    defensive finite-value handling of ``myTest``'s Spearman helper, so a
    malformed policy score produces ``None`` instead of a NaN warning.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("importance and policy scores must have the same length")
    y = np.where(np.isfinite(y), y, 0.0)
    s = np.where(np.isfinite(s), s, 0.0)
    idx = np.arange(max(0, int(sink)), len(y))
    yy, ss = y[idx], s[idx]
    res = {"spearman": None, "kendall": None, "recall_at_k": None}
    if len(yy) > 6 and yy.std() > 0 and ss.std() > 0:
        r = spearmanr(yy, ss).statistic
        t = kendalltau(yy, ss).statistic
        res["spearman"] = float(r) if np.isfinite(r) else None
        res["kendall"] = float(t) if np.isfinite(t) else None
        k = min(max(1, int(round(frac * len(y)))), max(len(y) - sink, 1))
        top_y = set(np.argsort(-yy, kind="stable")[:k].tolist())
        top_s = set(np.argsort(-ss, kind="stable")[:k].tolist())
        res["recall_at_k"] = len(top_y & top_s) / k
    return res


def jaccard_keep(keep_a: np.ndarray, keep_b: np.ndarray) -> float:
    a = set(np.flatnonzero(keep_a).tolist())
    b = set(np.flatnonzero(keep_b).tolist())
    return len(a & b) / max(1, len(a | b))


@torch.no_grad()
def eval_keep_sets_remove(model, ids: torch.Tensor, y: torch.Tensor, p_ref: torch.Tensor,
                          m_eff: int, keep_masks: Sequence[np.ndarray],
                          batch_units: int = 16) -> dict:
    """Remove-only damage of a policy's keep set.

    For each keep mask the prompt tokens with ``keep==False`` are physically
    deleted from the prompt (remaining tokens keep their original RoPE
    positions); the reference continuation Y[:-1] is appended and scored.
    Returns per-policy mean per-step KL and delta-NLL of the continuation.
    """
    N = ids.shape[1]
    m = int(m_eff)
    p_ref = p_ref[:m]
    dev = ids.device
    logp_ref = torch.log(p_ref.clamp_min(1e-30))
    n_step = m
    step = torch.arange(n_step, device=dev)
    y_tok = y[0]
    nll_ref = (-logp_ref[step, y_tok[step]]).mean().item() if n_step > 0 else 0.0

    M = len(keep_masks)
    kl_means = np.zeros(M, dtype=np.float64)
    delta_nlls = np.zeros(M, dtype=np.float64)
    # rows with different kept counts have different lengths -> batch per length
    by_len: Dict[int, List[int]] = {}
    for i, keep in enumerate(keep_masks):
        mask = np.asarray(keep, dtype=bool)
        if mask.shape != (N,) or not mask.any():
            raise ValueError("invalid keep set")
        by_len.setdefault(int(mask.sum()), []).append(i)
    for _n_keep, row_ids in by_len.items():
        for b0 in range(0, len(row_ids), batch_units):
            chunk_ids = row_ids[b0:b0 + batch_units]
            seqs, poss = [], []
            for rid in chunk_ids:
                keep = keep_masks[rid]
                idx = torch.tensor(np.flatnonzero(np.asarray(keep, dtype=bool)).tolist(),
                                   device=dev, dtype=torch.long)
                seq = torch.cat([ids[:, idx], y[:, : m - 1]], dim=1)
                pos = torch.cat([idx, torch.arange(N, N + m - 1, device=dev)])[None]
                seqs.append(seq[0])
                poss.append(pos[0])
            seqs = torch.stack(seqs, 0)
            poss = torch.stack(poss, 0)
            logp = torch.log_softmax(cached_rows(model, seqs, poss, m).float(), dim=-1)
            kl = divergence_rows(p_ref, logp, "kl")  # [B, m]
            kl_vals = kl[:, :m_eff].mean(dim=1).cpu().numpy()
            if n_step > 0:
                nll = (-logp[:, step, y_tok[step]]).mean(dim=1)
                dn = (nll - nll_ref).cpu().numpy()
            else:
                dn = np.zeros(len(chunk_ids), dtype=np.float64)
            for j, rid in enumerate(chunk_ids):
                kl_means[rid] = float(kl_vals[j])
                delta_nlls[rid] = float(dn[j])
    if not np.isfinite(kl_means).all() or not np.isfinite(delta_nlls).all():
        raise FloatingPointError("non-finite policy damage")
    return {"kl_remove_mean": kl_means, "delta_nll_remove": delta_nlls}
