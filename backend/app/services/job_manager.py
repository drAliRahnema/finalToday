"""In-process FIFO job manager (one GPU worker, progress, cancellation, persistence)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from ..config import get_settings

log = logging.getLogger(__name__)


class JobCancelled(Exception):
    """Raised from inside a running job when cancellation is requested."""


class JobManager:
    def __init__(self, max_workers: int = 1) -> None:
        settings = get_settings()
        self.runs_dir: Path = settings.runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._max_keep = int(settings.max_jobs_keep)
        self._load_existing()
        for i in range(max(1, max_workers)):
            threading.Thread(target=self._loop, name=f"job-worker-{i}", daemon=True).start()

    # ------------------------------------------------------------------ persistence
    def _path(self, job_id: str) -> Path:
        return self.runs_dir / f"{job_id}.json"

    def _save(self, job: dict[str, Any]) -> None:
        try:
            payload = {k: v for k, v in job.items() if k != "fn"}
            tmp = self._path(job["id"]).with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
            os.replace(tmp, self._path(job["id"]))
        except Exception:  # pragma: no cover - best effort
            log.exception("failed saving job %s", job.get("id"))

    def _load_existing(self) -> None:
        files = sorted(self.runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files[: self._max_keep]:
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                if "id" not in job:
                    continue
                # interrupted jobs from a previous process are marked failed
                if job.get("status") in ("queued", "running"):
                    job["status"] = "error"
                    job["error"] = "interrupted by server restart"
                    job["finished_at"] = job.get("finished_at") or time.time()
                self._jobs[job["id"]] = job
            except Exception:
                log.warning("ignoring unreadable run file %s", path)

    # ------------------------------------------------------------------ worker
    def _loop(self) -> None:
        while True:
            job = None
            with self._lock:
                queued = [j for j in self._jobs.values() if j["status"] == "queued"]
                if queued:
                    queued.sort(key=lambda j: j["created_at"])
                    job = queued[0]
                    job["status"] = "running"
                    job["started_at"] = time.time()
                    job["stage"] = "starting"
                    job["progress"] = 0.01
                    job["_cancel"] = threading.Event()
            if job is None:
                time.sleep(0.2)
                continue

            cancel_event: threading.Event = job["_cancel"]

            def progress(frac: float, stage: str) -> None:
                if cancel_event.is_set():
                    raise JobCancelled("cancelled by user")
                with self._lock:
                    job["progress"] = round(max(0.0, min(1.0, float(frac))), 4)
                    job["stage"] = str(stage)

            try:
                fn: Callable[[dict[str, Any], Callable[[float, str], None]], dict[str, Any]] = job["fn"]
                result = fn(job["params"], progress)
                with self._lock:
                    job["result"] = result
                    job["status"] = "done"
                    job["progress"] = 1.0
                    job["stage"] = "done"
            except JobCancelled:
                with self._lock:
                    job["status"] = "cancelled"
                    job["stage"] = "cancelled"
                    job["error"] = "cancelled by user"
            except Exception as exc:
                log.exception("job %s (%s) failed", job["id"], job["task"])
                with self._lock:
                    job["status"] = "error"
                    job["stage"] = "error"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["error_trace"] = traceback.format_exc(limit=6)
            finally:
                with self._lock:
                    job["finished_at"] = time.time()
                    job.pop("_cancel", None)
                    self._save(job)
                    self._trim_locked()

    def _trim_locked(self) -> None:
        finished = sorted(
            (j for j in self._jobs.values() if j["status"] in ("done", "error", "cancelled")),
            key=lambda j: j.get("finished_at") or j["created_at"],
        )
        while len(self._jobs) > self._max_keep and finished:
            victim = finished.pop(0)
            self._jobs.pop(victim["id"], None)
            try:
                self._path(victim["id"]).unlink(missing_ok=True)
            except Exception:
                pass

    # ------------------------------------------------------------------ API
    def submit(
        self,
        task: str,
        params: dict[str, Any],
        fn: Callable[[dict[str, Any], Callable[[float, str], None]], dict[str, Any]],
        cache_key: Optional[str] = None,
        summary: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, Any], bool]:
        with self._lock:
            if cache_key:
                for job in self._jobs.values():
                    if job.get("cache_key") == cache_key and job.get("status") == "done" and job.get("result"):
                        return self.public_detail(job, include_result=False), True
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id,
                "task": task,
                "params": params,
                "status": "queued",
                "progress": 0.0,
                "stage": "queued",
                "created_at": time.time(),
                "started_at": None,
                "finished_at": None,
                "error": None,
                "result": None,
                "fn": fn,
                "cache_key": cache_key,
            }
            if summary:
                job.update(summary)
            self._jobs[job_id] = job
            self._save(job)
            return self.public_detail(job, include_result=False), False

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [self.public_summary(j) for j in jobs[: int(limit)]]

    def cancel(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["error"] = "cancelled by user"
                job["finished_at"] = time.time()
                self._save(job)
            elif job["status"] == "running":
                ev = job.get("_cancel")
                if ev is not None:
                    ev.set()
                job["stage"] = "cancelling"
            return self.public_detail(job, include_result=False)

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job["status"] == "running":
                ev = job.get("_cancel")
                if ev is not None:
                    ev.set()
                return False  # cannot delete while GPU work is unwinding
            self._jobs.pop(job_id, None)
            try:
                self._path(job_id).unlink(missing_ok=True)
            except Exception:
                pass
            return True

    def public_summary(self, job: dict[str, Any]) -> dict[str, Any]:
        result = job.get("result")
        params = job.get("params") or {}
        stage = job.get("stage")
        runtime = None
        if job.get("started_at") and job.get("finished_at"):
            runtime = round(float(job["finished_at"] - job["started_at"]), 3)
        return {
            "id": job["id"],
            "task": job["task"],
            "status": job["status"],
            "progress": float(job.get("progress") or 0.0),
            "stage": stage or "",
            "created_at": job["created_at"],
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "error": job.get("error"),
            "model_id": params.get("model_id") or job.get("model_id"),
            "prompt_preview": job.get("prompt_preview") or params.get("prompt_preview"),
            "prompt_kind": job.get("prompt_kind") or params.get("prompt_kind"),
            "config": {
                k: v for k, v in params.items()
                if k in ("m", "frac", "sink", "max_tokens", "batch_units", "dataset_idx",
                         "observation_window", "apply_chat_template")
            },
            "runtime_s": runtime,
            "result_available": bool(result),
        }

    def public_detail(self, job: dict[str, Any], include_result: bool = True) -> dict[str, Any]:
        out = self.public_summary(job)
        if include_result:
            out["result"] = job.get("result")
        return out

    async def event_stream(self, job_id: str):
        """Server-Sent Events stream of job progress (JSON per event)."""
        last_key = None
        while True:
            job = self.get_job(job_id)
            if job is None:
                yield "event: error\ndata: {\"error\": \"job not found\"}\n\n"
                return
            data = self.public_detail(job, include_result=False)
            key = (data["status"], round(data["progress"], 4), data["stage"])
            if key != last_key:
                payload = json.dumps(data, ensure_ascii=False)
                yield f"event: progress\ndata: {payload}\n\n"
                last_key = key
            if data["status"] in ("done", "error", "cancelled"):
                yield f"event: final\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                return
            await asyncio.sleep(0.25)


_managers: dict[str, JobManager] = {}


def get_job_manager() -> JobManager:
    """One manager per process (tests can reset via reset_job_manager)."""
    if "default" not in _managers:
        _managers["default"] = JobManager()
    return _managers["default"]


def reset_job_manager() -> JobManager:
    _managers.pop("default", None)
    return get_job_manager()
