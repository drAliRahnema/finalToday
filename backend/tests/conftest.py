"""Pytest fixtures: isolated runs dir + FastAPI TestClient."""
from __future__ import annotations

import os
import tempfile

# Isolate persisted jobs/runs before settings/app import.
_RUNS_TMP = tempfile.mkdtemp(prefix="finaltoday-runs-")
os.environ.setdefault("FINAL_TODAY_RUNS_DIR", _RUNS_TMP)
os.environ.setdefault("FINAL_TODAY_DEVICE", "cpu")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c
