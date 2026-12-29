"""آزمون اجراگر با داده و قرارداد واقعی، بدون بارگذاری وزن یا اتصال شبکه."""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub import constants

import run_experiments as cli
from app import reference_ch4, reference_ch5, reference_reasoning, registry
from app.schemas import RunRequest
from app.services import dataset_store, engine_service, model_registry

MODEL = next(iter(registry.MODEL_SPECS))


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("تلاش برای اتصال شبکه یا بارگذاری مدل")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(model_registry, "load_model_bundle", forbidden)
    monkeypatch.setattr(model_registry, "is_model_cached", lambda mid: mid == MODEL)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *_: "snapshots/local/config.json")
    monkeypatch.setattr(model_registry, "unload", Mock())
    monkeypatch.setattr(reference_ch4, "run_all", forbidden)
    monkeypatch.setattr(reference_ch5, "run_all", forbidden)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Mock:
    def measure(params: cli.Record, progress: Callable[[float, str], None]) -> cli.Record:
        req = RunRequest.model_validate(params, strict=True)
        progress(0.5, "مرحلهٔ میانی")
        result: cli.Record = {
            "schema": 1, "model": {"id": req.model_id}, "task": req.task,
            "protocol": {"m_eff": min(2, req.m)}, "runtime_s": 0.25,
            "oracle": {"diffs": [[0.1, 0.2]]},
            "prompt": {"source": {"dataset_idx": req.dataset_idx}, "text": req.text},
        }
        if req.task == "methods":
            result["methods"] = [{"name": name} for name in engine_service.METHOD_NAMES]
        return result

    mock = Mock(side_effect=measure)
    monkeypatch.setattr(engine_service, "run_measurement", mock)
    return mock


def plan(profile: str, **overrides: Any) -> cli.Plan:
    opts = {"profile": profile, "models": None, "indices": None, "grid_json": None}
    return cli._plan(argparse.Namespace(**{**opts, **overrides}))


def run(root: Path, *args: str) -> int:
    return cli.main(["--output", str(root), "--models", MODEL, *args])


def manifest(root: Path) -> cli.Record:
    return json.loads(max((root / "metadata").glob("*.json")).read_bytes())


def test_profiles_and_live_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry.MODEL_SPECS, "new/model", {"id": "new/model"})
    smoke = plan("smoke")
    assert smoke.models == list(registry.MODEL_SPECS)
    assert smoke.per_model == 1 and smoke.inputs == [63]
    request, = smoke.requests("new/model")
    assert request["task"] == "methods" and request["text"] is None
    assert (request["m"], request["max_tokens"], request["batch_units"]) == (2, 32, 2)
    standard = plan("standard")
    assert standard.inputs == [row["idx"] for row in dataset_store.list_items()["items"]]
    assert standard.per_model == len(standard.inputs)
    standard_requests = list(standard.requests(MODEL))
    assert {r["dataset_idx"] for r in standard_requests} == set(standard.inputs)
    assert all(r["m"] == cli.DEFAULTS["m"] == 100 for r in standard_requests)
    grid = plan("grid")
    assert grid.per_model == 2592
    assert all(grid.axes[key] == levels for key, levels in cli.LEVELS.items())
    oracle, methods = grid.branches()
    assert oracle["observation_window"] == [32] and methods["observation_window"] == [4, 32, 128]


def test_exhaustive_is_lazy_and_guarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        engine: Mock, capsys: pytest.CaptureFixture[str]) -> None:
    full = plan("exhaustive", indices=["63"])
    assert full.per_model == 2 * 100 * 76 * 9 * 16 * 32 * 125 * 2
    assert full.axes["frac"] == [pct / 100 for pct in range(5, 81)]
    assert full.axes["max_tokens"] == list(range(32, 513, 32))
    first, second = islice(full.requests(MODEL), 2)
    assert first["m"] == 1 and first["task"] == "oracle"
    assert first["apply_chat_template"] != second["apply_chat_template"]
    args = ["--profile", "exhaustive", "--indices", "63"]
    for extra in ([], ["--resume", "--references"], ["--confirm-exhaustive", "--dry-run"]):
        assert run(tmp_path, *args, *extra) == 0
    assert str(full.per_model) in capsys.readouterr().out
    engine.assert_not_called()
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit):
        run(tmp_path, *args, "--confirm")
    execute = Mock()
    monkeypatch.setattr(cli, "_execute", execute)
    assert run(tmp_path, *args, "--confirm-exhaustive") == 0
    execute.assert_called_once()


def test_smoke_and_blocked(tmp_path: Path, engine: Mock, monkeypatch: pytest.MonkeyPatch,
                           capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setitem(registry.MODEL_SPECS, "missing/model", {"id": "missing/model"})
    assert cli.evidence(tmp_path) == {"runs": [], "references": []}
    assert cli.main(["--output", str(tmp_path), "--models", f"{MODEL},missing/model"]) == 1
    engine.assert_called_once()
    meta = manifest(tmp_path)
    assert meta["planned"] == meta["counts"]["completed"] == 1
    assert meta["blocked"][0]["model"] == "missing/model"
    assert meta["blocked"][0]["status"] == "blocked"
    assert meta["elapsed_s"] >= 0 and meta["status"] == "incomplete"
    assert "مرحلهٔ میانی" in capsys.readouterr().out
    assert "50.0%" in (tmp_path / "experiments.log").read_text("utf-8")
    item, = cli.evidence(tmp_path)["runs"]
    assert item == {"id": item["id"], "model": MODEL, "task": "methods", "dataset_idx": 63,
                    "m_eff": 2, "methods": len(engine_service.METHOD_NAMES),
                    "runtime_s": 0.25, "profile": "smoke"}
    raw = cli._raw(tmp_path, item["id"])
    doc = json.loads(raw.read_bytes())
    assert doc["params"] == engine.call_args.args[0]
    assert doc["result"]["oracle"]["diffs"] == [[0.1, 0.2]]
    assert doc["provenance"]["versions"]["torch"] and doc["provenance"]["code_sha256"]
    with (tmp_path / "summary.csv").open(encoding="utf-8") as stream:
        row, = csv.DictReader(stream)
    assert row["id"] == item["id"] and row["m"] == "2"
    read = Path.read_bytes

    def check_reads(path: Path) -> bytes:
        assert path != raw
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", check_reads)
    assert cli.evidence(tmp_path)["runs"] == [item]
    raw.unlink()
    assert cli.evidence(tmp_path)["runs"] == []


def test_resume_verifies_raw_code_versions_and_input(tmp_path: Path, engine: Mock,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(tmp_path) == run(tmp_path, "--resume") == 0
    assert engine.call_count == 1 and manifest(tmp_path)["counts"]["reused"] == 1
    raw, = tmp_path.glob("runs/*/*.json")
    raw.write_bytes(raw.read_bytes().replace(b"0.25", b"0.35"))
    assert run(tmp_path, "--resume") == 0 and engine.call_count == 2
    info = cli._provenance()
    monkeypatch.setattr(cli, "_provenance", lambda: info)
    info["versions"]["numpy"] = "0.0.0"
    assert run(tmp_path, "--resume") == 0 and engine.call_count == 3
    info["code_sha256"] = "changed"
    assert run(tmp_path, "--resume") == 0 and engine.call_count == 4
    original = dataset_store.get_item
    monkeypatch.setattr(dataset_store, "get_item", lambda i: {**(original(i) or {}), "prompt": "تغییر"})
    assert run(tmp_path, "--resume") == 0 and engine.call_count == 5
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *_: "snapshots/new/config.json")
    assert run(tmp_path, "--resume") == 0 and engine.call_count == 6
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *_: None)
    assert run(tmp_path, "--resume") == run(tmp_path, "--resume") == 0 and engine.call_count == 8
    assert len(cli.evidence(tmp_path)["runs"]) == 1


def test_custom_grid_and_text(tmp_path: Path, engine: Mock) -> None:
    config = tmp_path / "grid.json"
    config.write_text(json.dumps({"task": ["oracle", "methods"], "observation_window": [4, 8],
                                  "m": [2, 2], "text": ["متن آزمایشی برای بررسی مسیر ورودی دلخواه"]}), "utf-8")
    assert run(tmp_path, "--grid-json", str(config)) == 0
    assert engine.call_count == 3
    rows = cli.evidence(tmp_path)["runs"]
    assert len(rows) == 3 and all(row["dataset_idx"] is None for row in rows)
    assert rows[0]["task"] == "oracle" and rows[0]["methods"] == 0
    assert run(tmp_path, "--grid-json", '{"task":["oracle"]}', "--indices", "0,0", "63") == 0
    assert {r["dataset_idx"] for r in cli.evidence(tmp_path)["runs"]} == {None, 0, 63}


@pytest.mark.parametrize("args", [
    ["--models", "missing"], ["--indices", "-500"], ["--grid-json", '{"m":[101]}'],
    ["--grid-json", '{"max_tokens":[33]}'], ["--grid-json", '{"frac":[0.125]}'],
    ["--grid-json", '{"sink":[true]}'], ["--grid-json", '{"apply_chat_template":[1]}'],
    ["--grid-json", '{"m":[]}'], ["--grid-json", '{"other":[1]}'],
    ["--grid-json", '{"text":[" "]}'], ["--grid-json", '{"text":["متن"]}', "--indices", "0"],
    ["--profile", "exhaustive", "--grid-json", '{"m":[2]}'], ["--confirm-exhaustive"],
])
def test_invalid_input(tmp_path: Path, args: list[str], engine: Mock) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--output", str(tmp_path), *args])
    assert exc.value.code == 2 and not list(tmp_path.iterdir())
    engine.assert_not_called()


def test_failed_measurement_and_retry(tmp_path: Path, engine: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    unload = Mock()
    monkeypatch.setattr(model_registry, "unload", unload)
    valid = engine.side_effect
    engine.side_effect = [RuntimeError("وقفه"), {"runtime_s": 0}]
    assert run(tmp_path, "--indices", "0,63") == 1
    unload.assert_called_once_with(MODEL)
    assert manifest(tmp_path)["counts"]["failed"] == 2
    assert cli.evidence(tmp_path)["runs"] == []
    assert all(json.loads(p.read_bytes())["status"] == "failed" for p in tmp_path.glob("runs/*/*.json"))
    engine.side_effect = valid
    assert run(tmp_path, "--indices", "0,63", "--resume") == 0
    assert len(cli.evidence(tmp_path)["runs"]) == 2


def test_references_are_independent(tmp_path: Path, engine: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["--output", str(tmp_path), "--references"]
    assert cli.main([*args, "--dry-run"]) == 0 and not list(tmp_path.iterdir())
    one = {"name": "one", "status": "unsupported", "error": "علت", "source": reference_ch4.DELTA}
    two = {"name": "two", "status": "passed", "error": None, "metrics": {"steps": 4}}
    monkeypatch.setattr(reference_ch4, "run_all", lambda: [one])
    monkeypatch.setattr(reference_ch5, "run_all", lambda: [two])
    monkeypatch.setattr(reference_reasoning, "run_all", lambda: [two | {"name": "CD"}])
    assert cli.main(args) == 0
    assert cli.evidence(tmp_path) == {"runs": [], "references": [
        {k: r[k] for k in cli.REF_FIELDS} for r in (one, two, two | {"name": "CD"})]}
    assert not (tmp_path / "index.sqlite3").exists()
    engine.assert_not_called()
    monkeypatch.setattr(reference_ch4, "run_all", Mock(side_effect=ValueError("خطا")))
    assert cli.main([*args, "--profile", "smoke", "--models", MODEL]) == 1
    data = cli.evidence(tmp_path)
    assert len(data["runs"]) == 1 and data["references"][0]["status"] == "failed"
    file = tmp_path / "references" / "ch5.json"
    assert json.loads(file.read_bytes())["checks"] == [two]
    file.write_bytes(file.read_bytes().replace(b"passed", b"failed"))
    assert len(cli.evidence(tmp_path)["references"]) == 2


def test_interrupted_write_preserves_previous_file(tmp_path: Path) -> None:
    dest = tmp_path / "result.json"
    cli._save(dest, {"value": 1})
    with pytest.raises(KeyboardInterrupt), cli._atomic(dest) as file:
        file.write("{")
        raise KeyboardInterrupt
    assert json.loads(dest.read_bytes()) == {"value": 1}
    assert list(tmp_path.iterdir()) == [dest]


def test_real_engine_with_tiny_cpu_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_engine_unit import _tiny_model

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    class Tokenizer:
        def __call__(self, text: str, **kwargs: Any) -> SimpleNamespace:
            assert text == dataset_store.raw_prompt(63)
            return SimpleNamespace(input_ids=torch.arange(1, 33).reshape(1, 32))

        def decode(self, tokens: list[int], **kwargs: Any) -> str:
            return str(tokens)

    def bundle(model_id: str) -> cli.Record:
        assert constants.HF_HUB_OFFLINE and os.environ["HF_HUB_OFFLINE"] == "1"
        return {"model": _tiny_model(), "tokenizer": Tokenizer(), "model_dir": tmp_path,
                "spec": registry.MODEL_SPECS[model_id], "device": "cpu", "dtype": "float32"}

    monkeypatch.setattr(model_registry, "load_model_bundle", bundle)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        assert run(tmp_path, "--profile", "smoke") == 0
    finally:
        torch.set_num_threads(threads)
    assert not constants.HF_HUB_OFFLINE and os.environ["HF_HUB_OFFLINE"] == "0"
    row, = cli.evidence(tmp_path)["runs"]
    result = json.loads(cli._raw(tmp_path, row["id"]).read_bytes())["result"]
    assert len(result["oracle"]["diffs"]) == 32
    assert row["methods"] == len(engine_service.METHOD_NAMES) == len(result["methods"])
    from export_results import export
    from summarize_results import build, write_method_csv
    assert export(tmp_path) == 25
    group, = build(tmp_path, None)
    assert group["profile"] == "smoke" and group["run_ids"] == [row["id"]]
    assert group["importance_mean"] == result["oracle"]["mean"]
    assert group["fingerprint"]["model_id"] == MODEL
    assert group["fingerprint"]["sink"] == cli.DEFAULTS["sink"]
    assert build(tmp_path, "standard") == []
    write_method_csv([group], tmp_path / "summary_methods.csv")
    with (tmp_path / "summary_methods.csv").open(encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 25
    assert all(r["runs"] == "1" and r["spearman_mean"] != "nan" for r in summary)
    by_method = {r["method"]: r for r in summary}
    assert by_method["h2o"]["kl_ci_lo"] and by_method["h2o"]["kl_ci_hi"]
    assert by_method["h2o"]["kl_vs_random_p_holm"] != ""
    assert by_method["random"]["kl_vs_random_p_holm"] == ""
    output = tmp_path / "policies.csv"
    original = output.read_bytes()
    raw = cli._raw(tmp_path, row["id"])
    raw.write_bytes(raw.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        export(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        build(tmp_path, None)
    assert output.read_bytes() == original


def test_x5_budget_stability_across_fractions() -> None:
    from summarize_results import budget_stability

    def row(frac: float, method_scores: dict[str, float]) -> dict[str, object]:
        return {
            "profile": "grid", "model": MODEL, "snapshot": "snap", "code_sha256": "code",
            "dtype": "bfloat16", "chat_template": True,
            "controls": cli.DEFAULTS | {"frac": frac, "m": 12},
            "methods": [
                {"name": name, "spearman_n": 4, "spearman_mean": score}
                for name, score in method_scores.items()
            ] + [{"name": "full_kv", "spearman_n": 0, "spearman_mean": 0.0}],
        }

    rows = [
        row(0.2, {"h2o": 0.5, "snapkv": 0.3}), row(0.4, {"h2o": 0.6, "snapkv": 0.2}),
        row(0.8, {"h2o": 0.2, "snapkv": 0.6}),
    ]
    report, = budget_stability(rows, base_budget=0.2)
    assert report["model"] == MODEL and report["budget_percent"] == 20.0
    assert len(report["by_budget"]) == 3
    assert report["by_budget"][0]["spearman_order_vs_base"] == 1.0
    assert report["mean_order_stability_rho"] == pytest.approx(0.0)
    assert budget_stability(rows[:1]) == []


def test_summary_separates_controls_and_provenance() -> None:
    """Different settings on the same item are not independent replicates."""
    from summarize_results import _group_key

    doc = {"profile": "grid", "params": cli.DEFAULTS | {"model_id": MODEL},
           "provenance": {"snapshot": "v1"}, "result": {"model": {"dtype": "float32"},
           "prompt": {"source": {"chat_template": False}}}}
    key = _group_key(doc)
    assert key != _group_key(doc | {"profile": "smoke"})
    assert key != _group_key(doc | {"provenance": {"snapshot": "v2"}})
    for control, value in (("frac", 0.4), ("m", 2), ("apply_chat_template", False)):
        assert key != _group_key(doc | {"params": {**doc["params"], control: value}})