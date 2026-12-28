"""Async measurement jobs: create, list, inspect, stream (SSE), cancel/delete."""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from ..schemas import JobDetail, JobSummary, RunCreated, RunRequest
from ..services import dataset_store, engine_service
from ..services.job_manager import get_job_manager

router = APIRouter(prefix="/api/runs", tags=["runs"])


def _prompt_preview(body: RunRequest) -> tuple[str, str]:
    if body.dataset_idx is not None:
        try:
            raw = dataset_store.raw_prompt(body.dataset_idx)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        preview = raw.replace("\n", " ").strip()[:160]
        return preview, f"dataset:{body.dataset_idx}"
    text = (body.text or "").replace("\n", " ").strip()
    return text[:160], "custom"


@router.post("", response_model=RunCreated)
def create_run(body: RunRequest):
    preview, kind = _prompt_preview(body)
    params = body.model_dump()
    key = engine_service.cache_key(params)
    summary = {
        "model_id": body.model_id,
        "prompt_preview": preview,
        "prompt_kind": kind,
    }
    job, reused = get_job_manager().submit(
        task=body.task,
        params=params,
        fn=engine_service.run_measurement,
        cache_key=key,
        summary=summary,
    )
    return RunCreated(
        id=job["id"],
        status=job["status"],
        reused=reused,
        poll_url=f"/api/runs/{job['id']}",
        events_url=f"/api/runs/{job['id']}/events",
    )


@router.get("", response_model=list[JobSummary])
def list_runs(limit: int = Query(default=100, ge=1, le=500)):
    return get_job_manager().list_jobs(limit=limit)


@router.get("/{job_id}", response_model=JobDetail)
def get_run(job_id: str):
    job = get_job_manager().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"run {job_id} not found")
    return get_job_manager().public_detail(job)


@router.get("/{job_id}/events")
async def run_events(job_id: str):
    job = get_job_manager().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"run {job_id} not found")

    async def gen():
        async for chunk in get_job_manager().event_stream(job_id):
            yield chunk

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/{job_id}")
def delete_or_cancel_run(job_id: str) -> dict[str, Any]:
    mgr = get_job_manager()
    job = mgr.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"run {job_id} not found")
    if job["status"] in ("queued", "running"):
        out = mgr.cancel(job_id)
        return {"action": "cancel_requested", "job": out}
    ok = mgr.delete(job_id)
    if not ok:
        raise HTTPException(status_code=409, detail="run is still running; try again shortly")
    return {"action": "deleted", "id": job_id}


@router.post("/{job_id}/cancel")
def cancel_run(job_id: str):
    job = get_job_manager().cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"run {job_id} not found")
    return {"action": "cancel_requested", "job": job}
