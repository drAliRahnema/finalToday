"""Catalog & metadata endpoints: health, config, models, datasets, methods, findings."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from .. import registry
from ..config import get_settings
from ..schemas import (
    ConfigResponse,
    DatasetItem,
    DatasetListResponse,
    MethodInfo,
    ModelInfo,
)
from ..services import dataset_store, findings_service, model_registry

router = APIRouter(prefix="/api", tags=["catalog"])


@router.get("/evidence")
def get_evidence() -> dict:
    """Read batch measurements separately from historical findings."""
    from run_experiments import DEFAULT_ROOT, evidence

    return evidence(DEFAULT_ROOT)


@router.get("/health")
def health():
    s = get_settings()
    models = model_registry.list_models()
    return {
        "status": "ok",
        "app": s.app_name,
        "version": s.version,
        "engine": {
            "protocol": "remove_gap",
            "divergence": "KL(full||removed)",
            "methods": len(registry.METHOD_TO_GROUP),
            "clean_room_models": list(registry.MODEL_SPECS),
        },
        "device": model_registry.resolve_device(),
        "models_cached": [m["id"] for m in models if m["cached"]],
        "models_loaded": model_registry.loaded_ids(),
        "jobs": len(_safe_list_runs()),
    }


def _safe_list_runs():
    try:
        from ..services.job_manager import get_job_manager

        return get_job_manager().list_jobs(limit=500)
    except Exception:
        return []


@router.get("/config", response_model=ConfigResponse)
def config():
    s = get_settings()
    return ConfigResponse(
        app_name=s.app_name,
        version=s.version,
        protocol={
            "intervention": "remove_gap",
            "intervention_label_fa": "حذف فیزیکی توکن با نگه‌داشتن شناسه‌های اصلی جایگاه RoPE",
            "intervention_label_en": "Physical token removal keeping original RoPE position ids",
            "divergence": "KL(p_full || p_removed), full vocabulary",
            "importance": "imp(t_i) = Σ_{k=0}^{m_eff-1} KL(p_k || q_{i,k})",
            "sink_default": 4,
            "frac_default": 0.2,
            "truncation": "left",
            "eos_rule": "m_eff stops at the first EOS of the greedy continuation",
            "methods": 25,
        },
        limits={
            "m": [1, s.max_m],
            "frac": [s.min_frac, s.max_frac],
            "sink": [0, s.max_sink],
            "max_tokens": [32, s.max_prompt_tokens],
            "min_prompt_tokens": s.min_prompt_tokens,
            "batch_units": [1, s.max_batch_units],
        },
        device=model_registry.resolve_device(),
        models=list(registry.MODEL_SPECS),
        tasks=["oracle", "methods"],
    )


@router.get("/models", response_model=list[ModelInfo])
def models():
    return model_registry.list_models()


@router.post("/models/unload")
def models_unload(model_id: str | None = None):
    removed = model_registry.unload(model_id)
    return {"unloaded": removed, "loaded": model_registry.loaded_ids()}


@router.get("/methods", response_model=list[MethodInfo])
def methods():
    return findings_service.method_catalog()


@router.get("/datasets", response_model=DatasetListResponse)
def datasets():
    return dataset_store.list_items()


@router.get("/datasets/{item_id}", response_model=DatasetItem)
def dataset_item(item_id: int):
    it = dataset_store.get_item(item_id)
    if it is None:
        raise HTTPException(status_code=404, detail=f"dataset item {item_id} not found")
    return it


@router.get("/findings")
def findings(force: bool = Query(default=False)):
    return findings_service.load_findings(force=force)
