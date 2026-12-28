"""Model loading/caching service for the clean-room scratch models."""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import torch

from .. import registry
from ..config import get_settings
from ..engine.models_scratch import load_model, resolve_model_dir

log = logging.getLogger(__name__)

_lock = threading.RLock()
_models: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_cached_flags: dict[str, bool] = {}


def resolve_device() -> str:
    configured = get_settings().device
    if configured and configured != "auto":
        return configured
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def is_model_cached(model_id: str) -> bool:
    if model_id in _cached_flags:
        return _cached_flags[model_id]
    cached = False
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(model_id, local_files_only=True)
        cached = True
    except Exception:
        cached = False
    _cached_flags[model_id] = cached
    return cached


def loaded_ids() -> list[str]:
    with _lock:
        return list(_models)


def model_info(model_id: str) -> dict[str, Any]:
    spec = registry.MODEL_SPECS[model_id]
    return registry.spec_public(
        spec, cached=is_model_cached(model_id), loaded=model_id in _models
    )


def list_models() -> list[dict[str, Any]]:
    return [model_info(mid) for mid in registry.MODEL_SPECS]


def _dtype_for(model_id: str, device: str) -> torch.dtype:
    if not device.startswith("cuda"):
        return torch.float32
    if registry.MODEL_SPECS[model_id]["family"] == "gpt2":
        return torch.float32
    return torch.bfloat16


def load_model_bundle(model_id: str) -> dict[str, Any]:
    """Return {model, tokenizer, spec, model_dir, device, dtype}; load once (LRU)."""
    if model_id not in registry.MODEL_SPECS:
        raise KeyError(f"unknown model_id {model_id!r}")
    with _lock:
        if model_id in _models:
            _models.move_to_end(model_id)
            return _models[model_id]

        device = resolve_device()
        dtype = _dtype_for(model_id, device)
        log.info("loading model %s on %s (%s)", model_id, device, dtype)
        model, _cfg = load_model(model_id, dtype=dtype)
        model.to(device)
        model.eval()
        model_dir = Path(getattr(model, "model_dir", resolve_model_dir(model_id)))
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        bundle = {
            "model": model,
            "tokenizer": tokenizer,
            "spec": registry.MODEL_SPECS[model_id],
            "model_dir": model_dir,
            "device": device,
            "dtype": str(dtype).replace("torch.", ""),
        }

        max_cache = max(1, int(get_settings().max_model_cache))
        while len(_models) >= max_cache:
            old_id, _old = _models.popitem(last=False)
            log.info("evicting model %s from cache", old_id)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        _models[model_id] = bundle
        _cached_flags[model_id] = True
        return bundle


def unload(model_id: Optional[str] = None) -> list[str]:
    with _lock:
        if model_id is None:
            removed = list(_models)
            _models.clear()
        else:
            removed = [model_id] if _models.pop(model_id, None) is not None else []
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return removed


def model_payload(bundle: dict[str, Any]) -> dict[str, Any]:
    spec = bundle["spec"]
    return {
        "id": spec["id"],
        "name": spec["name"],
        "family": spec["family"],
        "params": spec["params"],
        "num_layers": spec["num_layers"],
        "num_heads": spec["num_heads"],
        "num_kv_heads": spec["num_kv_heads"],
        "head_dim": spec["head_dim"],
        "vocab_size": spec["vocab_size"],
        "context_length": spec["context_length"],
        "dtype": bundle["dtype"],
        "device": bundle["device"],
    }
