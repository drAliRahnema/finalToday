"""Offline integration and failure-path checks for actual chapter 5 notebooks."""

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

from app import reference_ch5 as ref

PIN = "656b1a9b5127056133a8730bd94537b0c52ce320"
CACHE_LENGTHS = {
    "qwen3": [7, 7], "qwen3-moe": [7, 7], "gemma3": [4, 7], "olmo3": [4, 7],
    "tiny-aya": [7, 7], "qwen3.5": [None, 7], "gemma4": [4, 7, None, None],
}
PLAIN = ("llama2", "llama3", "llama3.2", *CACHE_LENGTHS)
Results = dict[tuple[str, bool], dict[str, Any]]


@pytest.fixture(scope="module")
def checkout() -> Path:
    """Only a missing external checkout warrants skipping integration tests."""
    root = Path(os.getenv("FINAL_TODAY_CH5_ROOT") or ref.DEFAULT_ROOT).expanduser()
    if not (root / ".git").exists():
        pytest.skip(f"Integration requires the reference Git checkout at {root}")
    return root


@pytest.fixture(scope="module")
def results(checkout: Path) -> Results:
    """Evaluate the real pinned matrix once, disallowing Python network connections."""
    def offline(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Unexpected network connection")

    rng = torch.get_rng_state()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", offline)
        patch.setenv("FINAL_TODAY_CH5_ROOT", str(checkout))
        rows = ref.run_all()
    assert torch.equal(rng, torch.get_rng_state())
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    assert len({row["name"] for row in rows}) == len(rows) == 17
    for row in rows:
        assert row["revision"] == PIN and row["device"] == "cpu" and row["seed"] == 123
        assert row["status"] == "passed", row
        assert row["error"] is None and row["errors"] == []
        metrics = row["metrics"]
        assert metrics["logits_shape"] == [1, 7, 64]
        assert 0 < metrics["parameters"] < 100_000
        assert 0 < metrics["max_abs_logit"] < math.inf
    return {(r["family"], r["cached"]): r for r in rows}


def test_manifest(checkout: Path, results: Results) -> None:
    """Include every top-level notebook, not nested Transformers comparisons."""
    sources = {p.relative_to(checkout).as_posix() for p in checkout.glob("ch05/*/*.ipynb")
               if p.parent.name[:2] in {"07", "11", "12", "13", "15", "16", "17"}}
    assert {row["source"] for row in results.values()} == sources
    assert set(results) == {(name, False) for name in PLAIN} | {(name, True) for name in CACHE_LENGTHS}
    for (_, cached), row in results.items():
        assert cached == ("-plus-kv" in row["source"])


@pytest.mark.parametrize("name", PLAIN)
def test_plain_prefix(name: str, results: Results) -> None:
    """An uncached model must be causal; never claim it tested a persistent cache."""
    metrics = results[name, False]["metrics"]
    assert metrics["prefix_max_abs_diff"] <= 1e-5
    assert "cache_lengths" not in metrics and "max_abs_logit_diff" not in metrics


@pytest.mark.parametrize("name", CACHE_LENGTHS)
def test_real_cache(name: str, results: Results) -> None:
    """Check real state growth, reset, full forward and cross-notebook parity."""
    metrics = results[name, True]["metrics"]
    assert metrics["cache_positions"] == [4, 5, 6, 7]
    assert metrics["cache_lengths"] == CACHE_LENGTHS[name]
    assert metrics["config"] == results[name, False]["metrics"]["config"]
    assert metrics["atol"] == metrics["rtol"] == 1e-5
    for key in ("max_abs_logit_diff", "plain_max_abs_diff", "reset_max_abs_diff"):
        assert metrics[key] <= 1e-5 + 1e-5 * metrics["max_abs_logit"]


def test_distinct_architectures(results: Results) -> None:
    """Rule out reducing the sparse, hybrid and shared variants to dense attention."""
    dense = results["qwen3", False]["metrics"]
    moe = results["qwen3-moe", False]["metrics"]
    assert moe["parameters"] > dense["parameters"]
    assert 0 < moe["config"]["num_experts_per_tok"] < moe["config"]["num_experts"]
    assert results["qwen3.5", True]["metrics"]["recurrent_shape"] == [1, 2, 8, 8]
    assert results["gemma4", True]["metrics"]["config"]["num_kv_shared_layers"] == 2
    assert results["llama3", False]["metrics"]["config"]["dtype"] == "torch.bfloat16"
    assert results["llama3.2", False]["metrics"]["config"]["rope_freq"]["factor"] == 32


def test_definition_filter() -> None:
    """Even in a selected cell, ignore imports, assignments and unrelated definitions."""
    module = ModuleType("test_cell")
    text = """
import not_an_installed_dependency
weights = download()
class Model:
    def forward(self): return 42
def train(): raise RuntimeError
train()
"""
    ref._definitions(module, text, "test_cell", {"Model"})
    assert module.Model().forward() == 42
    assert not hasattr(module, "train") and not hasattr(module, "weights")


def test_missing_checkout(tmp_path: Path) -> None:
    rows = ref.run_all(tmp_path / "absent")
    assert len(rows) == 17
    assert all(r["status"] == "unsupported" and "absent" in r["error"] for r in rows)


def test_wrong_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ref, "_git", lambda *_: b"wrong-pin")
    rows = ref.run_all()
    assert len(rows) == 17
    assert all(r["status"] == "unsupported" and "wrong-pin" in r["errors"][0] for r in rows)
    assert all(r["metrics"] == {} for r in rows)


@pytest.mark.parametrize(("name", "modified"), [
    ("qwen3", "ch05/11_qwen3/standalone-qwen3-plus-kvcache.ipynb"),
    ("llama3", "ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb"),
    ("qwen3.5", "ch05/16_qwen3.5/qwen3_5_transformers.py"),
])
def test_modified_dependency(checkout: Path, monkeypatch: pytest.MonkeyPatch, name: str, modified: str) -> None:
    """Simulate a modified working tree in memory without touching the checkout."""
    read = Path.read_bytes

    def tampered(path: Path) -> bytes:
        return b"raise RuntimeError('unverified')" if path == checkout / modified else read(path)

    monkeypatch.setattr(Path, "read_bytes", tampered)
    family = next(f for f in ref._FAMILIES if f.name == name)
    with pytest.raises(ref.Unsupported, match="Modified source"):
        ref._load(checkout, family, bool(family.suffix))


def test_detect_decode_regression(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offset one interior decode step without changing the greedy token or final step."""
    load = ref._load
    families = tuple(f for f in ref._FAMILIES if f.name in {"qwen3", "qwen3-moe"})

    def altered(root: Path, family: ref._Family, cached: bool) -> ModuleType:
        module = load(root, family, cached)
        if family.name == "qwen3" and cached:
            forward = module.Qwen3Model.forward

            def offset(model: Any, ids: torch.Tensor, cache: Any = None) -> torch.Tensor:
                out = forward(model, ids, cache=cache)
                return out + 1 if cache is not None and model.current_pos == 5 else out

            module.Qwen3Model.forward = offset
        return module

    monkeypatch.setattr(ref, "_load", altered)
    monkeypatch.setattr(ref, "_FAMILIES", families)
    plain, bad, other_plain, other_cache = ref.run_all(checkout)
    assert plain["status"] == other_plain["status"] == other_cache["status"] == "passed"
    assert bad["status"] == "failed" and bad["errors"] == [bad["error"]]
    assert bad["metrics"]["max_abs_logit_diff"] > 0.9
    json.dumps(bad, allow_nan=False)


@pytest.mark.parametrize("invalid", [torch.full((1, 7, 64), torch.nan), torch.zeros(1, 1, 64)])
def test_invalid_logits(invalid: torch.Tensor) -> None:
    class Broken(torch.nn.Module):
        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return invalid

    with pytest.raises(ValueError, match="Invalid logits"):
        ref._forward(Broken(), torch.tensor([ref.TOKENS]), 64)