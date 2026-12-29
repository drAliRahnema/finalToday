"""API contract tests (catalog, validation, job lifecycle with a fake worker)."""
from __future__ import annotations

import json
import time

import pytest

from app.routers import runs as runs_router


def _wait(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/runs/{job_id}")
        assert r.status_code == 200
        data = r.json()
        if data["status"] in ("done", "error", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


def _fake_measure(params, progress):
    progress(0.2, "tokenizing")
    progress(0.6, "oracle:2/3")
    return {"schema": 1, "task": params["task"], "echo": params["text"], "tokens": [], "marker": "fake"}


def test_catalog_endpoints(client):
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["engine"]["methods"] == 25

    cfg = client.get("/api/config").json()
    assert cfg["protocol"]["intervention"] == "remove_gap"
    assert cfg["limits"]["m"][1] == 100

    models = client.get("/api/models").json()
    assert len(models) == 16
    assert {"references", "runs"} <= client.get("/api/evidence").json().keys()
    ids = {m["id"] for m in models}
    assert {"Qwen/Qwen3-0.6B", "google/gemma-3-270m"} <= ids
    for m in models:
        assert m["params_num"] > 0
        assert len(m["layer_types"]) == m["num_layers"]
        assert m["group_size"] >= 1

    methods = client.get("/api/methods").json()
    assert len(methods) == 25
    names = {m["name"] for m in methods}
    assert {"h2o", "snapkv", "full_kv", "streaming_llm", "pyramidkv", "adakv"} <= names
    for m in methods:
        assert m["group"] and m["group_color"].startswith("#")


def test_default_horizon_is_100() -> None:
    from app.schemas import RunRequest

    request = RunRequest(dataset_idx=0, model_id="Qwen/Qwen3-0.6B")
    assert request.m == 100


def test_datasets(client):
    d = client.get("/api/datasets")
    assert d.status_code == 200
    data = d.json()
    assert data["count"] == 90
    assert len(data["items"]) == 90
    assert len(data["categories"]) >= 3
    first = data["items"][0]
    detail = client.get(f"/api/datasets/{first['id']}")
    assert detail.status_code == 200
    assert detail.json()["prompt"]
    assert client.get("/api/datasets/999999").status_code == 404


def test_findings(client):
    f = client.get("/api/findings").json()
    assert f["available"] is True
    assert len(f["overview"]) == 4
    assert len(f["method_matrix"]) == 100
    assert "Future-KL" in f["report_markdown"]
    assert len(f["summaries"]) >= 1


def test_run_validation(client):
    # exactly one input source
    r = client.post("/api/runs", json={"dataset_idx": 0, "text": "both"})
    assert r.status_code == 422
    r = client.post("/api/runs", json={})
    assert r.status_code == 422
    # unknown model
    r = client.post("/api/runs", json={"model_id": "nope/nope", "text": "hello"})
    assert r.status_code == 422
    # out-of-range parameters
    r = client.post("/api/runs", json={"dataset_idx": 0, "m": 999})
    assert r.status_code == 422
    r = client.post("/api/runs", json={"dataset_idx": 0, "frac": 0.99})
    assert r.status_code == 422
    # missing dataset item
    r = client.post("/api/runs", json={"dataset_idx": 999999})
    assert r.status_code == 404


def test_job_lifecycle_and_cache(client, monkeypatch):
    monkeypatch.setattr(runs_router.engine_service, "run_measurement", _fake_measure)
    body = {"task": "oracle", "model_id": "Qwen/Qwen3-0.6B", "text": "cache test prompt 123", "m": 4}
    r = client.post("/api/runs", json=body)
    assert r.status_code == 200
    created = r.json()
    assert created["status"] in ("queued", "running", "done", "reused")
    job = _wait(client, created["id"])
    assert job["status"] == "done"
    assert job["progress"] == 1.0
    assert job["result"]["marker"] == "fake"
    assert job["result"]["echo"] == body["text"]
    assert job["runtime_s"] is not None

    # identical request is served from the job cache
    r2 = client.post("/api/runs", json=body)
    assert r2.status_code == 200
    assert r2.json()["reused"] is True
    assert r2.json()["id"] == created["id"]

    # SSE endpoint emits progress and a final event
    with client.stream("GET", f"/api/runs/{created['id']}/events") as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "event: final" in text
    assert '"status": "done"' in text

    # listing contains the job
    listing = client.get("/api/runs").json()
    assert any(j["id"] == created["id"] for j in listing)

    # deleting a finished job works
    d = client.delete(f"/api/runs/{created['id']}")
    assert d.status_code == 200
    assert d.json()["action"] == "deleted"
    assert client.get(f"/api/runs/{created['id']}").status_code == 404


def test_cancel_running_job(client, monkeypatch):
    def slow(params, progress):
        for i in range(100):
            progress(0.01 * i, f"oracle:{i}/100")
            time.sleep(0.02)
        return {"ok": True}

    monkeypatch.setattr(runs_router.engine_service, "run_measurement", slow)
    body = {"task": "oracle", "model_id": "Qwen/Qwen3-0.6B", "text": "cancel me please", "m": 4}
    created = client.post("/api/runs", json=body).json()
    # wait until it starts running
    for _ in range(40):
        st = client.get(f"/api/runs/{created['id']}").json()["status"]
        if st == "running":
            break
        time.sleep(0.02)
    r = client.post(f"/api/runs/{created['id']}/cancel")
    assert r.status_code == 200
    job = _wait(client, created["id"], timeout=5)
    assert job["status"] == "cancelled"
