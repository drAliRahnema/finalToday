"""CPU integration and failure-path tests for the pinned reference examples."""

from __future__ import annotations

import json
import math
import os
import socket
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from app import reference_ch4 as ref

@pytest.fixture(scope="module")
def checkout() -> Path:
    """Use a real clone when available; the project does not vendor the examples."""
    root = Path(os.getenv("FINAL_TODAY_CH4_ROOT") or ref.DEFAULT_ROOT).expanduser().resolve()
    if not (root / ".git").exists():
        pytest.skip(f"Integration requires the reference Git checkout at {root}")
    return root


@pytest.fixture(scope="module")
def results(checkout: Path) -> dict[str, dict[str, Any]]:
    """Run the actual script definitions offline, preserving the caller's RNG."""
    def offline(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Unexpected network connection")

    state = torch.get_rng_state()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", offline)
        patch.setenv("FINAL_TODAY_CH4_ROOT", str(checkout))
        rows = ref.run_all()
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    assert len({r["name"] for r in rows}) == len(rows) == 15
    for row in rows:
        assert row["revision"] == "656b1a9b5127056133a8730bd94537b0c52ce320"
        assert row["device"] == "cpu" and row["seed"] == 123
        assert row["status"] in {"passed", "failed", "unsupported"}
        assert (row["error"] is None) == (row["status"] == "passed")
    return {row["source"]: row for row in rows}


def test_complete_manifest(checkout: Path, results: dict[str, dict[str, Any]]) -> None:
    """Match every chapter script, including repeated MHA baselines."""
    scripts = {p.relative_to(checkout).as_posix() for p in checkout.glob("ch04/*/gpt_with_kv_*.py")}
    assert len(scripts) == 13
    assert results.keys() == scripts | {ref.DELTA, ref.MUON}


@pytest.mark.parametrize("source", [s for s in ref.CASES if "gpt_with_kv_" in s])
def test_parity(source: str, results: dict[str, dict[str, Any]]) -> None:
    """Check every prefill position and all single-token steps, not just the first token."""
    row = results[source]
    assert row["status"] == "passed", row
    m = row["metrics"]
    assert m["greedy_match"] and m["reset_match"]
    assert m["cached_tokens"] == m["uncached_tokens"]
    assert len(m["cached_tokens"]) == m["steps"] == 4
    assert m["cache_positions"] == [5, 6, 7, 8]
    assert len(m["per_position_max_abs_diff"]) == 8
    assert max(m["per_position_max_abs_diff"]) == m["max_abs_logit_diff"] <= m["atol"] == 1e-5
    assert m["cache_shapes"] and m["config"]["n_layers"] == 2


def test_variant_evidence(results: dict[str, dict[str, Any]]) -> None:
    """Distinguish physical caches and confirm nontrivial sparse settings."""
    by_name = {
        r["name"].split("/")[0]: r["metrics"] for r in results.values()
        if not r["source"].endswith(("_mha.py", "_ffn.py", "_cache.py"))
    }
    key = "trf_blocks.0.att.cache_k"
    assert by_name["03_kv-cache"]["cache_shapes"][key] == [1, 4, 16, 8]
    assert by_name["04_gqa"]["cache_shapes"][key] == [1, 2, 8, 8]
    assert by_name["05_mla"]["cache_shapes"]["trf_blocks.0.att.cache_c_kv"] == [1, 8, 8]
    assert by_name["06_swa"]["cache_shapes"][key] == [1, 3, 4, 8]
    assert by_name["06_swa"]["cache_shapes"]["trf_blocks.1.att.cache_k"] == [1, 8, 4, 8]
    cfg = by_name["07_moe"]["config"]
    assert 0 < cfg["num_experts_per_tok"] < cfg["num_experts"]
    assert by_name["09_dsa"]["config"]["topk"] < len(ref.PROMPT)
    assert by_name["09_dsa"]["cache_shapes"]["trf_blocks.0.att.cache_x"] == [1, 8, 32]
    assert set(by_name["10_kv-sharing"]["cache_shapes"]) == {key, "trf_blocks.0.att.cache_v"}


def test_deltanet_layer_only(results: dict[str, dict[str, Any]]) -> None:
    """Do not count the README's causal-prefix smoke test as GPT parity."""
    row = results[ref.DELTA]
    assert row["status"] == "unsupported" and "persistent cache" in row["error"]
    assert row["metrics"] == {
        "layer_prefix_match": True, "output_shape": [1, 8, 32], "estimated_state_bytes": 1024,
    }


def test_muon_step(results: dict[str, dict[str, Any]]) -> None:
    """Verify distinct finite updates, or an explicit missing PyTorch capability."""
    row = results[ref.MUON]
    if not hasattr(torch.optim, "Muon"):
        assert row["status"] == "unsupported" and "torch.optim.Muon" in row["error"]
        return
    assert row["status"] == "passed", row
    metrics = row["metrics"]
    assert metrics["steps"] == 1 and math.isfinite(metrics["loss"])
    assert metrics["update_l1"].keys() == {"Muon", "AdamW"}
    assert all(math.isfinite(x) and x > 0 for x in metrics["update_l1"].values())


def test_missing_root(tmp_path: Path) -> None:
    """Return complete diagnostics instead of an empty successful list."""
    rows = ref.run_all(tmp_path / "absent")
    assert len(rows) == 15
    assert all(r["status"] == "unsupported" and "absent" in r["error"] for r in rows)


def test_wrong_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse to execute another revision, including via a root override."""
    monkeypatch.setattr(ref, "_git", lambda *_: b"wrong-revision")
    rows = ref.run_all()
    assert all(r["status"] == "unsupported" and "wrong-revision" in r["error"] for r in rows)


def test_modified_file(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed on mismatched source bytes without changing the checkout."""
    monkeypatch.setattr(ref, "_git", lambda *_: b"unrelated blob")
    with pytest.raises(ref.Unsupported, match="Modified reference"):
        ref._load(checkout, next(iter(ref.CASES)))


def test_detect_decode_regression(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken cached forward must fail even if its argmax still agrees."""
    original = ref._load
    first, second = list(ref.CASES)[:2]

    def load(root: Path, source: str) -> ModuleType:
        module = original(root, source)
        if source == first:
            forward = module.GPTModel.forward

            def offset(model: Any, ids: torch.Tensor, use_cache: bool) -> torch.Tensor:
                out = forward(model, ids, use_cache=use_cache)
                return out + 1 if use_cache and ids.size(1) == 1 else out

            module.GPTModel.forward = offset
        return module

    monkeypatch.setattr(ref, "_load", load)
    monkeypatch.setattr(ref, "CASES", {key: ref.CASES[key] for key in (first, second)})
    bad, good = ref.run_all(checkout)
    assert bad["status"] == "failed" and "parity" in bad["error"]
    assert bad["metrics"]["greedy_match"] and bad["metrics"]["max_abs_logit_diff"] > 0.9
    assert good["status"] == "passed"


def test_stale_cache_rejected(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a no-op reset after a successful decode, before replay begins."""
    source = next(iter(ref.CASES))
    module = ref._load(checkout, source)
    monkeypatch.setattr(module.GPTModel, "reset_kv_cache", lambda self: None)
    with pytest.raises(ValueError, match="reset_kv_cache"):
        ref._parity(module, {}, {})


def test_nonfinite_logits(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject NaN before it can enter the JSON report."""
    source = next(iter(ref.CASES))
    module = ref._load(checkout, source)

    def invalid(model: Any, ids: torch.Tensor, use_cache: bool) -> torch.Tensor:
        return torch.full((*ids.shape, 64), torch.nan)

    monkeypatch.setattr(module.GPTModel, "forward", invalid)
    monkeypatch.setattr(ref, "_load", lambda *_: module)
    monkeypatch.setattr(ref, "CASES", {source: {}})
    row, = ref.run_all(checkout)
    assert row["status"] == "failed" and "Invalid logits" in row["error"]
    assert json.loads(json.dumps(row, allow_nan=False)) == row