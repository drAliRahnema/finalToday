"""Offline integration and negative controls for the pinned Qwen3 references."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest
import torch

from app import reference_reasoning as ref

PIN = "4a43236459670b92989a5771a9ca31c506ab0c9c"
Rows = list[dict[str, Any]]


@pytest.fixture(scope="module")
def checkout() -> Path:
    """Skip external integration only if the checkout itself is absent."""
    root = Path(os.getenv("FINAL_TODAY_REASONING_ROOT") or ref.DEFAULT_ROOT).expanduser()
    if not (root / ".git").exists():
        pytest.skip(f"Missing reference checkout at {root}")
    return root


@pytest.fixture(scope="module")
def rows(checkout: Path) -> Rows:
    """Check real sources, no network, deterministic JSON and caller RNG restoration."""
    def offline(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Unexpected network connection")

    before = torch.get_rng_state()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", offline)
        patch.setenv("FINAL_TODAY_REASONING_ROOT", str(checkout))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            results = ref.run_all()
        assert results == ref.run_all(checkout)
    assert torch.equal(before, torch.get_rng_state())
    assert json.loads(json.dumps(results, allow_nan=False)) == results
    assert len({r["name"] for r in results}) == len(results) == 3
    assert [r["source"] for r in results] == ["chC/01_main-chapter-code/chC_main.ipynb",
                                                "chD/chD_main.ipynb", "chD/chD_main.ipynb"]
    for row in results:
        assert row["revision"] == PIN and row["seed"] == ref.SEED == 123
        assert row["device"] == "cpu" and row["status"] == "passed", row
        assert row["error"] is None and row["errors"] == []
    return results


def test_same_weight_cached_logits(rows: Rows) -> None:
    """Every token, including prefill and intermediate decode positions, must agree."""
    metrics = rows[0]["metrics"]
    assert metrics["weight_tensors"] == 25 and 0 < metrics["parameters"] < 100_000
    assert metrics["config"]["dtype"] == "torch.float32"
    assert metrics["config"]["tie_embeddings"] is False
    assert metrics["logits_shape"] == [1, 7, 64]
    assert metrics["cache_positions"] == [4, 5, 6, 7]
    assert metrics["atol"] == metrics["rtol"] == 1e-5
    for key in ("full", "cached", "engine_cache", "notebook_cache", "reset"):
        assert 0 <= metrics[f"{key}_max_abs_diff"] < 1e-5


def test_4b_config(rows: Rows) -> None:
    """Check the explicit head dimension, not hidden size divided by attention heads."""
    metrics = rows[1]["metrics"]
    assert metrics["repo_id"] == "Qwen/Qwen3-4B-Base"
    assert set(metrics["upstream_sizes"]) == {"0.6B", "1.7B", "4B", "8B", "14B", "32B"}
    assert metrics["config"] == dict(vocab_size=151936, context_length=40960, emb_dim=2560,
                                     n_heads=32, n_layers=36, hidden_dim=9728, head_dim=128,
                                     qk_norm=True, n_kv_groups=8, rope_base=1_000_000.0)
    assert metrics["hf_fixture"]["head_dim"] == 128
    for item in metrics["local_configs"]:
        assert Path(item["path"]).is_file() and item["model"].startswith("Qwen/Qwen3-")


def test_both_weight_layouts(rows: Rows) -> None:
    """The real upstream loader must agree for explicit and shared output weights."""
    metrics = rows[2]["metrics"]
    assert metrics["tied_hf_tensors"] == 24 and metrics["untied_hf_tensors"] == 25
    assert max(metrics["tied_max_abs_diff"], metrics["untied_max_abs_diff"]) < 1e-5


def test_missing_checkout(tmp_path: Path) -> None:
    results = ref.run_all(tmp_path / "absent")
    assert len(results) == 3
    assert all(r["status"] == "unsupported" and "absent" in r["error"] for r in results)
    json.dumps(results, allow_nan=False)


def test_wrong_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ref, "_git", lambda *_: b"wrong-pin")
    results = ref.run_all()
    assert all(r["status"] == "unsupported" and "wrong-pin" in r["error"] for r in results)
    assert all(r["metrics"] == {} for r in results)


@pytest.mark.parametrize(("source", "affected"), [
    (ref.CH_C, {0}), (ref.CH_D, {1, 2}), (ref.APPENDIX, {1}), (ref.QWEN, {1, 2}),
])
def test_unverified_source(checkout: Path, monkeypatch: pytest.MonkeyPatch,
                           source: str, affected: set[int]) -> None:
    """An altered notebook or imported helper is never parsed or executed."""
    read = Path.read_bytes

    def modified(path: Path) -> bytes:
        return b"invalid syntax!" if path == checkout / source else read(path)

    monkeypatch.setattr(Path, "read_bytes", modified)
    for index, row in enumerate(ref.run_all(checkout)):
        if index in affected:
            assert row["status"] == "unsupported" and f"Modified source {source}" in row["error"]
        else:
            assert row["status"] == "passed", row


def test_bad_intermediate_logits(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A constant shift preserves argmax and would escape final-token-only checks."""
    forward = ref.engine.Qwen3Model.forward

    def shifted(model: ref.engine.Qwen3Model, ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        result = forward(model, ids, **kwargs)
        if "cache" in result and result["cache"].length == 5:
            result["logits"] = result["logits"] + 1
        return result

    monkeypatch.setattr(ref.engine.Qwen3Model, "forward", shifted)
    bad, config, mapping = ref.run_all(checkout)
    assert bad["status"] == "failed" and bad["error"]
    assert bad["metrics"]["cached_max_abs_diff"] > 0.9
    assert config["status"] == mapping["status"] == "passed"
    json.dumps(bad, allow_nan=False)


def test_local_config_mismatch(checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a config-only snapshot; the check must neither require nor fetch weights."""
    monkeypatch.setenv("FINAL_TODAY_HF_HOME", str(tmp_path))
    folder = tmp_path / "hub/models--Qwen--Qwen3-1.7B-Base/snapshots/local"
    folder.mkdir(parents=True)
    path = folder / "config.json"
    hf = dict(vocab_size=151936, max_position_embeddings=32768, hidden_size=2048,
              num_attention_heads=16, num_hidden_layers=28, intermediate_size=6144,
              head_dim=128, num_key_value_heads=8, rope_theta=1_000_000.0)
    path.write_text(json.dumps(hf), encoding="utf-8")
    metrics: dict[str, Any] = {}
    ref._configuration(checkout, metrics)
    assert {"model": "Qwen/Qwen3-1.7B-Base", "path": str(path)} in metrics["local_configs"]
    path.write_text(json.dumps(hf | {"head_dim": 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="head_dim"):
        ref._configuration(checkout, {})


def test_incorrect_weight_mapping(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A K/V swap has matching shapes but must fail exact parameter comparison."""
    load = ref.engine._load_safetensors

    def swapped(folder: Path) -> dict[str, torch.Tensor]:
        state = load(folder)
        k, v = (f"model.layers.0.self_attn.{name}_proj.weight" for name in ("k", "v"))
        state[k], state[v] = state[v], state[k]
        return state

    monkeypatch.setattr(ref.engine, "_load_safetensors", swapped)
    parity, config, bad = ref.run_all(checkout)
    assert parity["status"] == config["status"] == "passed"
    assert bad["status"] == "failed" and "AssertionError" in bad["error"]


@pytest.mark.parametrize("invalid", [torch.full((1, 7, 64), torch.nan), torch.zeros(1, 7, 63),
                                     torch.zeros(1, 7, 64, dtype=torch.bfloat16)])
def test_invalid_logits(invalid: torch.Tensor) -> None:
    class Broken(torch.nn.Module):
        def forward(self, ids: torch.Tensor, cache: Any = None) -> torch.Tensor:
            return invalid

    with pytest.raises(ValueError, match="Invalid logits"):
        ref._logits(Broken(), torch.tensor([ref.TOKENS]))