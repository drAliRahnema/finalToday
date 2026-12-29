"""Unit tests for the local model parity report helper."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

import verify_models as verify


def _row(model: str, status: str = "passed") -> dict[str, Any]:
    return {"model": model, "status": status, "error": None}


def test_report_merges_old_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "model_checks.json"
    output.write_text(json.dumps({"protocol": "old", "checks": [_row("old/model")]}), encoding="utf-8")

    def fake(model_id: str, _device: str, _dtype: str = "auto") -> dict[str, Any]:
        return _row(model_id, "failed" if model_id == "bad/model" else "passed")

    monkeypatch.setattr(verify, "check_model", fake)
    rc = verify.main(["--models", "new/model", "bad/model", "--output", str(output)])
    assert rc == 1
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["protocol"] == "same-token-ids vs Transformers"
    assert [r["model"] for r in data["checks"]] == ["bad/model", "new/model", "old/model"]
    assert {r["model"]: r["status"] for r in data["checks"]}["bad/model"] == "failed"


def test_warning_is_not_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "model_checks.json"

    def fake(model_id: str, _device: str, _dtype: str = "auto") -> dict[str, Any]:
        return {"model": model_id, "status": "warning", "warning": "outside tolerance"}

    monkeypatch.setattr(verify, "check_model", fake)
    assert verify.main(["--models", "warn/model", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["checks"][0]["status"] == "warning"


def test_dtype_selection() -> None:
    assert verify._dtype_for("cuda:0") == torch.bfloat16
    assert verify._dtype_for("cpu") == torch.float32