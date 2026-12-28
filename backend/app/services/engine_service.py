"""Run real Future-KL measurements on the clean-room models (remove-only protocol)."""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

import numpy as np
import torch
from scipy.stats import spearmanr

from .. import registry
from ..engine.methods import (
    METHOD_NAMES,
    capture_layers,
    eval_keep_sets_remove,
    jaccard_keep,
    k_budget,
    rank_metrics,
    run_methods_on_layers,
)
from ..engine.oracle import (
    eos_ids_from_hf,
    generate_ref,
    oracle_importance,
)
from . import dataset_store, model_registry

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]


def _safe_spearman(a: list[float], b: list[float]) -> Optional[float]:
    if len(a) < 3:
        return None
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.std() == 0 or arr_b.std() == 0:
        return None
    r = spearmanr(arr_a, arr_b).statistic
    return round(float(r), 4) if np.isfinite(r) else None


def oracle_kept_mask(imp: np.ndarray, N: int, frac: float, sink: int) -> np.ndarray:
    """SINK forced + top (K - sink) among the rest; K = round(frac*N) (thesis rule)."""
    sink_n = min(int(sink), N)
    K = min(k_budget(N, frac), max(N - sink_n, 1))
    keep = np.zeros(N, dtype=bool)
    if sink_n:
        keep[:sink_n] = True
    n_rest = max(K - sink_n, 0)
    rest = np.arange(sink_n, N)
    if n_rest > 0 and rest.size > 0:
        n_rest = min(n_rest, rest.size)
        order = np.argsort(-imp[rest], kind="stable")[:n_rest]
        keep[rest[order]] = True
    return keep


def _decode_token(tok, tid: int) -> str:
    try:
        s = tok.decode([int(tid)], skip_special_tokens=False)
    except Exception:
        s = str(tid)
    if s == "":
        s = f"<{int(tid)}>"
    return s.replace("\n", "⏎")


def resolve_prompt(params: dict[str, Any], tokenizer) -> tuple[str, dict[str, Any]]:
    """Build the model input text (chat template when available) and source metadata."""
    apply_tpl = bool(params.get("apply_chat_template", True))
    has_tpl = bool(getattr(tokenizer, "chat_template", None))
    if params.get("dataset_idx") is not None:
        idx = int(params["dataset_idx"])
        item = dataset_store.get_item(idx)
        if item is None:
            raise ValueError(f"dataset item {idx} not found")
        raw_text = item["prompt"]
        source: dict[str, Any] = {
            "kind": "dataset",
            "dataset_idx": idx,
            "category": item["category"],
            "language": item["language"],
        }
    else:
        raw_text = str(params.get("text") or "").strip()
        if not raw_text:
            raise ValueError("custom text is empty")
        source = {"kind": "custom", "language": "fa" if any("\u0600" <= c <= "\u06ff" for c in raw_text) else "en"}
    if apply_tpl and has_tpl:
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": raw_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            source["chat_template"] = True
            return text, source
        except Exception:
            log.warning("chat template failed; falling back to raw prompt", exc_info=True)
    source["chat_template"] = False
    return raw_text, source


def _build_token_rows(tokens_ids: list[int], tokens_text: list[str], imp: np.ndarray,
                      sink: int, kept_mask: np.ndarray) -> list[dict[str, Any]]:
    N = len(tokens_ids)
    max_imp = float(np.max(imp)) if N else 0.0
    # dense ranks (1 = most important) with stable tie-breaking
    order = np.argsort(-imp, kind="stable")
    ranks = np.empty(N, dtype=np.int64)
    ranks[order] = np.arange(1, N + 1)
    rows = []
    for i in range(N):
        val = float(imp[i])
        rows.append({
            "i": i,
            "id": int(tokens_ids[i]),
            "text": tokens_text[i],
            "is_sink": i < int(sink),
            "importance": round(val, 6),
            "normalized": round(val / max_imp, 5) if max_imp > 0 else 0.0,
            "rank": int(ranks[i]),
            "kept_by_oracle": bool(kept_mask[i]),
        })
    return rows


@torch.no_grad()
def run_measurement(params: dict[str, Any], progress: ProgressFn) -> dict[str, Any]:
    """Execute one oracle or oracle+methods run; returns a JSON-safe result dict."""
    t0 = time.time()
    progress(0.01, "model:loading")
    model_id = str(params["model_id"])
    task = str(params.get("task") or "oracle")
    frac = float(params["frac"])
    sink = int(params["sink"])
    m_req = int(params["m"])
    max_tokens = int(params["max_tokens"])
    batch_units = int(params["batch_units"])
    obs_window = int(params.get("observation_window", 32))

    bundle = model_registry.load_model_bundle(model_id)
    model = bundle["model"]
    tok = bundle["tokenizer"]
    spec = bundle["spec"]
    model_dir = bundle["model_dir"]
    device = bundle["device"]

    progress(0.05, "tokenizing")
    prompt_text, source = resolve_prompt(params, tok)
    ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] > max_tokens:
        ids = ids[:, -max_tokens:]  # thesis rule: left truncation
    N = int(ids.shape[1])
    from ..config import get_settings

    settings = get_settings()
    if N < settings.min_prompt_tokens:
        raise ValueError(
            f"prompt too short after tokenization (N={N}); need at least {settings.min_prompt_tokens} tokens"
        )
    context = int(getattr(model, "context_length", spec["context_length"]))
    m = max(1, min(m_req, context - N - 2, settings.max_m))
    if m < 1:
        raise ValueError(f"context too short for prompt N={N} with context={context}")

    token_ids = [int(x) for x in ids[0].tolist()]
    token_texts = [_decode_token(tok, tid) for tid in token_ids]

    progress(0.09, "generating_continuation")
    eos_ids = eos_ids_from_hf(model_dir, tok)
    y, m_eff = generate_ref(model, ids, m, eos_ids=eos_ids)
    cont_ids = [int(x) for x in y[0, :m_eff].tolist()]
    cont_texts = [_decode_token(tok, tid) for tid in cont_ids]
    cont_full_text = tok.decode(cont_ids, skip_special_tokens=False) if cont_ids else ""

    progress(0.13, "oracle:reference")
    R = oracle_importance(
        model,
        ids,
        y,
        m_eff,
        mode="remove_gap",
        batch_units=batch_units,
        return_p_ref=True,
        progress=lambda done, total: progress(
            0.15 + 0.55 * (done / max(1, total)), f"oracle:{done}/{total}"
        ),
    )
    imp = np.asarray(R.imp, dtype=np.float64)
    N = int(ids.shape[1])
    kept_mask = oracle_kept_mask(imp, N, frac, sink)
    tokens_rows = _build_token_rows(token_ids, token_texts, imp, sink, kept_mask)

    result: dict[str, Any] = {
        "schema": 1,
        "task": task,
        "protocol": {
            "intervention": "remove_gap",
            "label": "Future-KL (remove-only, original RoPE positions)",
            "divergence": "KL(full || removed), full vocabulary",
            "horizon_requested": m_req,
            "horizon_used": m,
            "m_eff": int(m_eff),
            "frac": frac,
            "sink": sink,
            "budget": int(k_budget(N, frac)),
            "oracle_kept_count": int(kept_mask.sum()),
            "max_tokens": max_tokens,
            "batch_units": batch_units,
            "apply_chat_template": bool(source.get("chat_template", False)),
        },
        "model": model_registry.model_payload(bundle),
        "prompt": {
            "source": source,
            "text": prompt_text,
            "raw_length_tokens": N,
            "truncated": bool(N >= max_tokens),
        },
        "tokens": tokens_rows,
        "continuation": {
            "ids": cont_ids,
            "tokens": [
                {"id": tid, "text": txt, "step": k, "prob_ref": round(float(R.p_ref[k, tid].item()), 5)}
                for k, (tid, txt) in enumerate(zip(cont_ids, cont_texts))
            ],
            "text": cont_full_text,
        },
        "oracle": {
            "importance": [round(float(v), 6) for v in imp.tolist()],
            "total": round(float(imp.sum()), 6),
            "mean": round(float(imp.mean()), 6),
            "max": round(float(imp.max()), 6),
            "diffs": [
                [round(float(v), 5) for v in row]
                for row in np.asarray(R.diffs, dtype=np.float64).tolist()
            ],
            "kept_indices": [int(i) for i in np.flatnonzero(kept_mask).tolist()],
        },
    }

    if task == "methods":
        progress(0.72, "capturing_attention")
        layers = capture_layers(model, ids)
        progress(0.76, "methods:0/25")
        res = run_methods_on_layers(
            layers,
            N,
            frac=frac,
            sink=sink,
            observation_window=obs_window,
            names=list(METHOD_NAMES),
            progress=lambda done, total: progress(
                0.76 + 0.12 * (done / max(1, total)), f"methods:{done}/{total}"
            ),
        )
        progress(0.88, "evaluating_methods")
        names = list(res.keys())
        keep_masks = [res[nm]["keep"] for nm in names]
        ev = eval_keep_sets_remove(model, ids, y, R.p_ref, m_eff, keep_masks)

        methods_out: list[dict[str, Any]] = []
        xs: list[float] = []
        ys: list[float] = []
        for j, nm in enumerate(names):
            rm = rank_metrics(imp, res[nm]["imp"], frac, sink=sink)
            jacc = round(float(jaccard_keep(res[nm]["keep"], kept_mask)), 4)
            delta_nll = round(float(ev["delta_nll_remove"][j]), 5)
            kl_rm = round(float(ev["kl_remove_mean"][j]), 5)
            group = registry.METHOD_TO_GROUP.get(nm, "baseline")
            gmeta = registry.METHOD_GROUPS[group]
            scores = np.asarray(res[nm]["imp"], dtype=np.float64)
            max_s = float(np.max(scores)) if scores.size else 0.0
            norm_scores = (scores / max_s) if max_s > 0 else scores
            if res[nm]["has_scores"] and rm["spearman"] is not None and np.isfinite(delta_nll):
                xs.append(float(rm["spearman"]))
                ys.append(delta_nll)
            methods_out.append({
                "name": nm,
                "label_fa": registry.METHOD_LABELS_FA.get(nm, nm),
                "group": group,
                "group_label_fa": gmeta["label_fa"],
                "group_label_en": gmeta["label_en"],
                "group_color": gmeta["color"],
                "spearman": rm["spearman"],
                "kendall": rm["kendall"],
                "recall_at_k": rm["recall_at_k"],
                "jaccard": jacc,
                "delta_nll": delta_nll,
                "kl_remove": kl_rm,
                "kept_count": int(res[nm]["kept_count"]),
                "budget": int(res[nm]["budget"]),
                "has_scores": bool(res[nm]["has_scores"]),
                "note": res[nm]["note"],
                "scores": [round(float(v), 5) for v in norm_scores.tolist()],
                "keep": [bool(b) for b in np.asarray(res[nm]["keep"], dtype=bool).tolist()],
                "per_layer_kept": [int(x) for x in res[nm]["per_layer_kept"]],
            })
        result["methods"] = methods_out
        result["methods_meta"] = {
            "count": len(methods_out),
            "observation_window": obs_window,
            "criterion_rho_rho_vs_damage": _safe_spearman(xs, ys),
            "damage_protocol": "remove dropped prompt tokens (original RoPE positions kept)",
            "aggregation": "per-layer real attention + post-RoPE Q/K; token-level keep = sink + budget-ranked consensus",
        }

    progress(0.98, "finalizing")
    result["runtime_s"] = round(time.time() - t0, 2)
    progress(1.0, "done")
    return result


def cache_key(params: dict[str, Any]) -> str:
    """Deterministic hash of all parameters that influence the result."""
    import hashlib
    import json

    relevant = {
        k: params.get(k)
        for k in (
            "task", "model_id", "dataset_idx", "text", "m", "frac", "sink",
            "max_tokens", "batch_units", "observation_window", "apply_chat_template",
        )
    }
    if relevant.get("text"):
        relevant["text_hash"] = hashlib.sha256(str(relevant.pop("text")).encode("utf-8")).hexdigest()
    blob = json.dumps(relevant, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
