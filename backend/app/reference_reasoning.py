"""Offline Qwen3 engine checks against the pinned reasoning-from-scratch appendices."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import torch
from torch import nn

from .config import Settings
from .engine import models_scratch as engine
from .reference_ch5 import ATOL, PREFILL, RTOL, TOKENS, Unsupported, _compare, _definitions, _git

REVISION = "4a43236459670b92989a5771a9ca31c506ab0c9c"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "ref" / "reasoning-from-scratch"
SEED = 123
CH_C = "chC/01_main-chapter-code/chC_main.ipynb"
CH_D = "chD/chD_main.ipynb"
APPENDIX = "reasoning_from_scratch/appendix_c.py"
QWEN = "reasoning_from_scratch/qwen3.py"
MODEL_DEFS = {"RMSNorm", "FeedForward", "compute_rope_params", "apply_rope",
              "GroupedQueryAttention", "TransformerBlock", "Qwen3Model", "KVCache"}
LOG = logging.getLogger(__name__)
Record = dict[str, Any]


def _verified(root: Path, source: str) -> bytes:
    """Use the bytes checked against the Git blob, never a second read of the path."""
    try:
        data = (root / source).read_bytes()
    except OSError as exc:
        raise Unsupported(f"Unavailable source {source}: {exc}") from exc
    if data != _git(root, "cat-file", "blob", f"{REVISION}:{source}"):
        raise Unsupported(f"Modified source {source} differs from {REVISION}")
    LOG.debug("Verified %s: %d bytes", source, len(data))
    return data


def _cells(root: Path, source: str) -> Iterator[tuple[str, str]]:
    """Yield only code text and its location; never start a kernel."""
    for index, cell in enumerate(json.loads(_verified(root, source))["cells"], 1):
        if cell["cell_type"] == "code":
            yield f"{source}:cell-{index}", "".join(cell["source"])


def _chapter_d(root: Path) -> str:
    """Confirm which configuration, model and loader the actual notebook uses."""
    imports: set[tuple[str | None, str]] = set()
    calls: set[str] = set()
    repo_id = None
    for filename, text in _cells(root, CH_D):
        for node in ast.walk(ast.parse(text, filename)):
            if isinstance(node, ast.ImportFrom):
                imports.update((node.module, alias.name) for alias in node.names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                calls.add(node.func.id)
                if node.func.id == "download_from_huggingface_from_snapshots":
                    repo_id = next(ast.literal_eval(k.value) for k in node.keywords if k.arg == "repo_id")
                if node.func.id == "Qwen3Model" and ast.unparse(node.args[0]) != "QWEN3_CONFIG_4B":
                    raise ValueError("Unexpected Chapter D model configuration")
    required = {("reasoning_from_scratch.appendix_c", "QWEN3_CONFIG_4B"),
                ("reasoning_from_scratch.qwen3", "Qwen3Model"),
                ("reasoning_from_scratch.qwen3", "load_hf_weights_into_qwen")}
    if not required <= imports or not {"Qwen3Model", "load_hf_weights_into_qwen"} <= calls:
        raise ValueError("Missing Chapter D imports or calls")
    if repo_id != "Qwen/Qwen3-4B-Base":
        raise ValueError(f"Unexpected Chapter D repository {repo_id}")
    return repo_id


def _module(name: str) -> ModuleType:
    """Supply only PyTorch and redirect the upstream weight-tying notice off stdout."""
    module = ModuleType(name)
    module.torch, module.nn, module.print = torch, nn, LOG.debug
    return module


def _state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Normalize only the upstream RMSNorm parameter suffix, not the weight layout."""
    return {key.removesuffix(".scale") + ".weight" if key.endswith(".scale") else key: tensor
            for key, tensor in model.state_dict().items()}


def _logits(model: nn.Module, ids: torch.Tensor, cache: Any = None) -> torch.Tensor:
    """Validate the raw output before any casts, comparisons or JSON reductions."""
    start = time.perf_counter()
    result = model(ids, cache=cache)
    logits = result["logits"] if isinstance(result, dict) else result
    if (logits.shape != (*ids.shape, 64) or logits.dtype != torch.float32
            or logits.device.type != "cpu" or not torch.isfinite(logits).all()):
        raise ValueError(f"Invalid logits: {logits.shape}, {logits.dtype}, {logits.device} or non-finite")
    LOG.debug("%s ids=%s cached=%s shape=%s elapsed=%.4fs", type(model).__module__, ids.tolist(),
              cache is not None, tuple(logits.shape), time.perf_counter() - start)
    return logits


def _parity(root: Path, metrics: Record) -> None:
    """Compare full and incremental forwards with exactly the notebook's weights."""
    module = _module("chC_main")
    configs: dict[str, Record] = {}
    for filename, text in _cells(root, CH_C):
        _definitions(module, text, filename, MODEL_DEFS)
        configs.update(_configs(text, filename))
    cfg = configs["QWEN_CONFIG_06_B"] | dict(vocab_size=64, context_length=16, emb_dim=24,
                                         n_heads=4, head_dim=8, n_layers=2, hidden_dim=48,
                                         n_kv_groups=2, dtype=torch.float32, tie_embeddings=False)
    reference = module.Qwen3Model(cfg).float().eval()
    model = engine.Qwen3Model(cfg, dtype=torch.float32).float().eval()
    weights = _state(reference)
    model.load_state_dict(weights, strict=True)
    torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
    ids = torch.tensor([TOKENS], dtype=torch.long)
    metrics.update(config=cfg | {"dtype": "torch.float32"}, tokens=list(TOKENS),
                   parameters=sum(p.numel() for p in model.parameters()), atol=ATOL, rtol=RTOL,
                   cache_positions=[], weight_tensors=len(weights))
    full = _logits(reference, ids)
    actual = _logits(model, ids)
    metrics["logits_shape"] = list(full.shape)
    _compare(actual, full, metrics, "full_max_abs_diff")

    upstream = module.KVCache(model.n_layers)
    cache = engine.KVCache(model.n_layers)
    expected_parts: list[torch.Tensor] = []
    actual_parts: list[torch.Tensor] = []
    for end in range(PREFILL, ids.size(1) + 1):
        chunk = ids[:, :end] if end == PREFILL else ids[:, end - 1:end]
        expected_parts.append(_logits(reference, chunk, upstream))
        actual_parts.append(_logits(model, chunk, cache))
        metrics["cache_positions"].append(cache.length)
        if cache.length != end or reference.current_pos != end:
            raise ValueError(f"Cache cursors {cache.length}, {reference.current_pos} != {end}")
        torch.testing.assert_close(cache.pos, torch.arange(end)[None])
        for layer in range(model.n_layers):
            pair = upstream.get(layer)
            if any(t.shape != (1, model.n_kv_heads, end, model.head_dim) for t in pair):
                raise ValueError(f"Wrong KV shape at layer {layer}, position {end}")
            torch.testing.assert_close(cache.get(layer), pair, atol=ATOL, rtol=RTOL)
    decoded, expected = torch.cat(actual_parts, dim=1), torch.cat(expected_parts, dim=1)
    _compare(decoded, expected, metrics, "cached_max_abs_diff")
    _compare(decoded, actual, metrics, "engine_cache_max_abs_diff")
    _compare(expected, full, metrics, "notebook_cache_max_abs_diff")
    upstream.reset()
    reference.reset_kv_cache()
    cache.reset()
    if cache.length or cache.pos is not None or reference.current_pos or any(upstream.get_all()):
        raise ValueError("Stale cache after reset")
    prefix = ids[:, :PREFILL]
    _compare(_logits(model, prefix, cache), _logits(reference, prefix, upstream), metrics, "reset_max_abs_diff")


def _configs(text: str | bytes, source: str) -> dict[str, Record]:
    """Read literal Qwen dictionaries without importing upstream download helpers."""
    configs: dict[str, Record] = {}
    for node in ast.parse(text, source).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        name = ast.unparse(node.targets[0])
        if name.startswith(("QWEN3_CONFIG_", "QWEN_CONFIG_")):
            configs[name] = {ast.literal_eval(k): ast.literal_eval(v)
                             for k, v in zip(node.value.keys, node.value.values)
                             if k is not None and ast.literal_eval(k) != "dtype"}
    return configs


def _check_config(hf: Record, expected: Record, label: str) -> None:
    """Compare every architecture field, excluding the separately selected runtime dtype."""
    actual = engine.qwen3_cfg_from_hf(hf)
    LOG.debug("%s HF=%s converted=%s expected=%s", label, hf, actual, expected)
    diff = {k: (actual.get(k), v) for k, v in expected.items() if actual.get(k) != v}
    if diff:
        raise ValueError(f"{label}: configuration mismatch (engine, upstream): {diff}")


def _configuration(root: Path, metrics: Record) -> None:
    """Check 4B independently of cache availability and inspect local metadata only."""
    repo_id = _chapter_d(root)
    configs = _configs(_verified(root, APPENDIX), APPENDIX)
    four = configs["QWEN3_CONFIG_4B"]
    # Independent HF-shaped fixture: 2560 / 32 is NOT the correct head dimension.
    hf = dict(vocab_size=151936, max_position_embeddings=40960, hidden_size=2560,
              num_attention_heads=32, num_hidden_layers=36, intermediate_size=9728,
              head_dim=128, num_key_value_heads=8, rope_theta=1_000_000.0)
    metrics.update(config=four, repo_id=repo_id, hf_fixture=hf, upstream_sizes=[], local_configs=[])
    _check_config(hf, four, "4B fixture")
    sizes = {name.removeprefix("QWEN3_CONFIG_").replace("_", "."): cfg for name, cfg in configs.items()}
    sizes["0.6B"] = _configs(_verified(root, QWEN), QWEN)["QWEN_CONFIG_06_B"]
    hub = Settings().hf_home / "hub"
    for size, expected in sizes.items():
        # The dense variants share the 4B fixture's remaining architecture fields.
        variant = hf | dict(hidden_size=expected["emb_dim"], num_attention_heads=expected["n_heads"],
                            num_hidden_layers=expected["n_layers"], intermediate_size=expected["hidden_dim"])
        _check_config(variant, expected, f"{size} upstream round trip")
        metrics["upstream_sizes"].append(size)
        for suffix in ("", "-Base"):
            name = f"Qwen3-{size}{suffix}"
            folder = hub / f"models--Qwen--{name}" / "snapshots"
            paths = sorted(folder.glob("*/config.json"))
            if f"Qwen/{name}" == repo_id:
                local = root / "chD/qwen3-4b-base/config.json"
                if local.is_file():
                    paths.append(local)
            # Official Qwen3-*-Base configs keep the native 32768 context, while the
            # instruct sizes documented in the notebook use 40960 (32B) or larger.
            local_expected = expected | ({"context_length": 32768} if suffix == "-Base" else {})
            for path in paths:
                _check_config(json.loads(path.read_bytes()), local_expected, str(path))
                metrics["local_configs"].append({"model": f"Qwen/{name}", "path": str(path)})


def _mapping(root: Path, metrics: Record) -> None:
    """Exercise both real loaders with tiny, distinct synthetic HF tensors, tied and untied."""
    _chapter_d(root)
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise Unsupported(f"Cannot build the local checkpoint: {exc}") from exc

    module = _module("chD_qwen3")
    _definitions(module, _verified(root, QWEN).decode(), QWEN, MODEL_DEFS | {"load_hf_weights_into_qwen"})
    hf = dict(vocab_size=64, max_position_embeddings=16, hidden_size=24, num_attention_heads=4,
              num_hidden_layers=2, intermediate_size=48, head_dim=8, num_key_value_heads=2)
    shapes = {"self_attn.q_proj": (32, 24), "self_attn.k_proj": (16, 24), "self_attn.v_proj": (16, 24),
              "self_attn.o_proj": (24, 32), "self_attn.q_norm": (8,), "self_attn.k_norm": (8,),
              "input_layernorm": (24,), "post_attention_layernorm": (24,), "mlp.gate_proj": (48, 24),
              "mlp.up_proj": (48, 24), "mlp.down_proj": (24, 48)}
    params = {f"model.layers.{i}.{key}.weight": torch.randn(shape, dtype=torch.float32) * 0.1
              for i in range(2) for key, shape in shapes.items()}
    params["model.embed_tokens.weight"] = torch.randn(64, 24, dtype=torch.float32)
    params["model.norm.weight"] = torch.randn(24, dtype=torch.float32)
    ids = torch.tensor([TOKENS], dtype=torch.long)
    with TemporaryDirectory(prefix="reasoning-qwen3-") as temp:
        folder = Path(temp)
        for tied, label in ((True, "tied"), (False, "untied")):
            hf["tie_word_embeddings"] = tied
            if not tied:
                params["lm_head.weight"] = torch.randn(64, 24, dtype=torch.float32)
            (folder / "config.json").write_text(json.dumps(hf), encoding="utf-8")
            save_file(params, str(folder / "model.safetensors"))
            model, cfg = engine.load_qwen3(folder, dtype=torch.float32)
            model.eval()
            reference = module.Qwen3Model(cfg | {"dtype": torch.float32}).float().eval()
            module.load_hf_weights_into_qwen(reference, {k: cfg[k] for k in ("n_layers", "hidden_dim")}, params)
            for candidate in (model, reference):
                if (candidate.out_head.weight is candidate.tok_emb.weight) != tied:
                    raise ValueError(f"Incorrect {label} output head")
            torch.testing.assert_close(model.state_dict(), _state(reference), atol=0, rtol=0)
            metrics[f"{label}_hf_tensors"] = len(params)
            _compare(_logits(model, ids), _logits(reference, ids), metrics, f"{label}_max_abs_diff")


def run_all(root: str | Path | None = None) -> list[Record]:
    """Return independent JSON records without changing the caller's CPU RNG state."""
    start = time.perf_counter()
    checkout = Path(root or os.getenv("FINAL_TODAY_REASONING_ROOT") or DEFAULT_ROOT).expanduser()
    checks = (("chC/qwen3-parity", CH_C, _parity), ("chD/qwen3-4b-config", CH_D, _configuration),
              ("chD/qwen3-weight-mapping", CH_D, _mapping))
    rows: list[Record] = []
    for name, source, check in checks:
        tick = time.perf_counter()
        metrics: Record = {}
        row: Record = dict(name=name, source=source, revision=REVISION, seed=SEED, device="cpu",
                           metrics=metrics, error=None, errors=[])
        try:
            head = _git(checkout, "rev-parse", "HEAD").decode().strip()
            if head != REVISION:
                raise Unsupported(f"Expected {REVISION}, found {head}")
            with (torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.inference_mode(),
                torch.autocast("cpu", enabled=False)):
                torch.default_generator.manual_seed(SEED)
                check(checkout, metrics)
            row["status"] = "passed"
        except Exception as exc:  # Preserve other results when a reference or comparison fails.
            unsupported = isinstance(exc, Unsupported)
            error = f"{type(exc).__name__}: {exc}"
            row.update(status="unsupported" if unsupported else "failed", error=error, errors=[error])
            LOG.log(logging.WARNING if unsupported else logging.ERROR, "%s: %s", name, error,
                    exc_info=not unsupported)
        rows.append(row)
        LOG.info("%s: %s %.4fs metrics=%s", name, row["status"], time.perf_counter() - tick, metrics)
    LOG.info("Reasoning: %d checks in %.3fs", len(rows), time.perf_counter() - start)
    return rows


def main() -> int:
    """Print strict JSON to stdout and diagnostics to stderr and an optional log file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Local reasoning-from-scratch checkout")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(1)
    rows = run_all(args.root)
    print(json.dumps(rows, indent=2, allow_nan=False))
    return int(any(row["status"] != "passed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())