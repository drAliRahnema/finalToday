"""Offline CPU forward checks for the pinned chapter 5 notebooks, independent of the engine."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn

REVISION = "656b1a9b5127056133a8730bd94537b0c52ce320"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "ref" / "LLMs-from-scratch"
LOG = logging.getLogger(__name__)
SEED = 123
TOKENS = (1, 7, 3, 11, 5, 13, 9)
PREFILL = 4
ATOL = 1e-5
RTOL = 1e-5


@dataclass(frozen=True)
class _Family:
    """One plain notebook and, only where upstream supplies it, its cache sibling."""

    name: str
    stem: str
    model: str
    suffix: str = ""

    def source(self, cached: bool) -> str:
        return f"ch05/{self.stem}{self.suffix if cached else ''}.ipynb"


_LLAMA2 = _Family("llama2", "07_gpt_to_llama/converting-gpt-to-llama2", "Llama2Model")
_FAMILIES = (
    _LLAMA2,
    _Family("llama3", "07_gpt_to_llama/converting-llama2-to-llama3", "Llama3Model"),
    _Family("llama3.2", "07_gpt_to_llama/standalone-llama32", "Llama3Model"),
    _Family("qwen3", "11_qwen3/standalone-qwen3", "Qwen3Model", "-plus-kvcache"),
    _Family("qwen3-moe", "11_qwen3/standalone-qwen3-moe", "Qwen3Model", "-plus-kvcache"),
    _Family("gemma3", "12_gemma3/standalone-gemma3", "Gemma3Model", "-plus-kvcache"),
    _Family("olmo3", "13_olmo3/standalone-olmo3", "Olmo3Model", "-plus-kv-cache"),
    _Family("tiny-aya", "15_tiny-aya/standalone-tiny-aya", "TinyAyaModel", "-plus-kv-cache"),
    _Family("qwen3.5", "16_qwen3.5/qwen3.5", "Qwen3_5Model", "-plus-kv-cache"),
    _Family("gemma4", "17_gemma4/standalone-gemma4", "Gemma4DenseModel", "-plus-kvcache"),
)
_MODEL_DEFS = {
    "RMSNorm", "SiLU", "FeedForward", "MoEFeedForward", "CohereLayerNorm",
    "precompute_rope_params", "compute_rope", "compute_rope_params", "apply_rope",
    "MultiHeadAttention", "GroupedQueryAttention", "TransformerBlock", "repeat_kv",
    "Gemma4RMSNorm", "Gemma4FeedForward", "Gemma4Attention", "Gemma4DenseBlock",
    "_Qwen3_5ConfigAdapter", "Qwen3_5LinearAttentionCache", "KVCache",
}
_QWEN_HELPER = "ch05/16_qwen3.5/qwen3_5_transformers.py"


class Unsupported(Exception):
    """A required local source cannot be authenticated against the pin."""


def _git(root: Path, *args: str) -> bytes:
    """Disable replacement objects and network access, including partial-clone fetches."""
    try:
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-c", "protocol.allow=never", *args],
            cwd=root, stderr=subprocess.PIPE, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unsupported(f"Cannot verify {root} {args}: {exc}") from exc


def _verified(root: Path, source: str) -> bytes:
    """Parse only the same bytes we checked; never reopen a verified path for execution."""
    try:
        data = (root / source).read_bytes()
    except OSError as exc:
        raise Unsupported(f"Unavailable source {source}: {exc}") from exc
    if data != _git(root, "cat-file", "blob", f"{REVISION}:{source}"):
        raise Unsupported(f"Modified source {source} differs from {REVISION}")
    return data


def _definitions(module: ModuleType, text: str, filename: str, names: set[str]) -> None:
    """Select top-level definitions only. The trust boundary is the Git pin, not AST filtering."""
    tree = ast.parse(text, filename=filename)
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if tree.body:
        exec(compile(tree, filename, "exec"), vars(module))


def _notebook(root: Path, source: str, module: ModuleType, names: set[str]) -> None:
    """Read notebook JSON without a kernel, imports, global assignments or example calls."""
    notebook = json.loads(_verified(root, source))
    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] == "code":
            _definitions(module, "".join(cell["source"]), f"{source}:cell-{index}", names)


def _qwen_helper(root: Path) -> type[nn.Module]:
    """Bind the pinned helper's native PyTorch path without importing from sys.path."""
    helper = ModuleType("qwen3_5_transformers")
    helper.torch, helper.nn, helper.F = torch, nn, nn.functional
    # Mirror the helper's optional-kernel shims; do not execute module-level statements.
    helper.ACT2FN = {"silu": nn.functional.silu}
    helper.is_fast_path_available = False
    helper.causal_conv1d_fn = helper.causal_conv1d_update = None
    helper.chunk_gated_delta_rule = helper.fused_recurrent_gated_delta_rule = None
    helper.FusedRMSNormGated = None
    helper.print = LOG.debug
    _definitions(helper, _verified(root, _QWEN_HELPER).decode(), _QWEN_HELPER, {
        "_NotebookLogger", "Qwen3_5RMSNormGated", "Qwen3_5GatedDeltaNet", "l2norm",
        "apply_mask_to_padding_states", "torch_causal_conv1d_update",
        "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
    })
    helper.logger = helper._NotebookLogger()
    return helper.Qwen3_5GatedDeltaNet


def _load(root: Path, family: _Family, cached: bool) -> ModuleType:
    """Give every notebook fresh globals, including explicit cross-file dependencies."""
    source = family.source(cached)
    module = ModuleType(source.removesuffix(".ipynb").replace("/", "."))
    module.torch, module.nn, module.math = torch, nn, math
    if family.name == "llama3":
        _notebook(root, _LLAMA2.source(False), module, {"RMSNorm", "SiLU", "FeedForward", "compute_rope"})
    if family.name == "qwen3.5":
        module.Qwen3_5GatedDeltaNet = _qwen_helper(root)
    _notebook(root, source, module, _MODEL_DEFS | {family.model})
    if hasattr(module, "KVCache") != cached:
        raise ValueError(f"Unexpected KVCache API in {source}")
    return module


def _config(name: str) -> dict[str, Any]:
    """Shrink dimensions while preserving each architecture's distinctive branches."""
    cfg: dict[str, Any] = dict(vocab_size=64, context_length=16, emb_dim=32, hidden_dim=64,
                               n_heads=4, n_layers=2, dtype=torch.float32)
    local_global = ["sliding_attention", "full_attention"]
    if name == "llama2":
        return cfg
    if name in ("llama3", "llama3.2"):
        cfg.update(n_kv_groups=2, rope_base=500_000.0, rope_freq=None)
        if name == "llama3":
            cfg["dtype"] = torch.bfloat16  # Conversion block casts its inputs explicitly.
        else:
            cfg["rope_freq"] = dict(factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                    original_context_length=8192)
        return cfg

    cfg["head_dim"] = 8
    if name in ("qwen3", "qwen3-moe", "qwen3.5", "gemma3"):
        cfg.update(n_kv_groups=2, qk_norm=True, rope_base=1_000_000.0)
    if name in ("gemma3", "olmo3", "tiny-aya", "gemma4"):
        cfg.update(sliding_window=4, layer_types=local_global)
    if name == "qwen3-moe":
        cfg.update(num_experts=4, num_experts_per_tok=2, moe_hidden_dim=24, rope_base=10_000_000.0)
    elif name == "gemma3":
        cfg.update(rope_local_base=10_000.0, query_pre_attn_scalar=8)
    elif name == "olmo3":
        cfg.update(n_kv_heads=2, attention_bias=False, rms_norm_eps=1e-6, rope_base=500_000.0,
                   rope_type="yarn", rope_factor=8.0, rope_orig_max=8192, rope_attention_factor=1.2079441541679836)
    elif name == "tiny-aya":
        cfg.update(n_kv_heads=2, attention_bias=False, layer_norm_eps=1e-5, rope_base=50_000.0,
                   tie_word_embeddings=True, logit_scale=1.0)
    elif name == "qwen3.5":
        cfg.update(layer_types=["linear_attention", "full_attention"], partial_rotary_factor=0.25,
                   rope_base=10_000_000.0, linear_num_key_heads=2, linear_num_value_heads=2,
                   linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4)
    elif name == "gemma4":
        cfg.update(n_layers=4, layer_types=local_global * 2, n_kv_heads=1, global_head_dim=16,
                   num_kv_shared_layers=2, use_double_wide_mlp=True, tie_word_embeddings=True,
                   vocab_size_per_layer_input=64, hidden_size_per_layer_input=8, layer_norm_eps=1e-6,
                   rope_local_base=10_000.0, rope_global_base=1_000_000.0, rope_global_type="proportional",
                   rope_global_partial_rotary_factor=0.25, final_logit_softcap=30.0)
    elif name != "qwen3":
        raise ValueError(f"Unknown family: {name}")
    return cfg


def _forward(model: nn.Module, ids: torch.Tensor, vocab_size: int, **kwargs: Any) -> torch.Tensor:
    """Reject incorrect or non-finite logits before computing any JSON metrics."""
    start = time.perf_counter()
    logits = model(ids, **kwargs)
    if logits.shape != (*ids.shape, vocab_size) or not torch.isfinite(logits).all():
        raise ValueError(f"Invalid logits for {ids.tolist()}: shape={tuple(logits.shape)} or non-finite")
    LOG.debug("%s ids=%s cached=%s shape=%s elapsed=%.4fs", type(model).__name__, ids.tolist(),
              bool(kwargs), tuple(logits.shape), time.perf_counter() - start)
    return logits.float()


def _compare(actual: torch.Tensor, expected: torch.Tensor, metrics: dict[str, Any], key: str) -> None:
    """Compare all positions and vocabulary entries, retaining the measured error on failure."""
    metrics[key] = (actual.double() - expected.double()).abs().max().item()
    LOG.debug("%s=max(abs(actual-expected))=%g atol=%g rtol=%g", key, metrics[key], ATOL, RTOL)
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


def _decode(model: Any, cache: Any, cfg: dict[str, Any], ids: torch.Tensor,
            metrics: dict[str, Any]) -> torch.Tensor:
    """Prefill once and feed single tokens beyond the local attention window."""
    pieces: list[torch.Tensor] = []
    positions: list[int] = []
    metrics["cache_positions"] = positions
    for end in range(PREFILL, ids.size(1) + 1):
        chunk = ids[:, :end] if end == PREFILL else ids[:, end - 1:end]
        pieces.append(_forward(model, chunk, cfg["vocab_size"], cache=cache))
        positions.append(model.current_pos)
        if model.current_pos != end:
            raise ValueError(f"Cache cursor {model.current_pos} != {end}")
        lengths: list[int | None] = []
        for i in range(cfg["n_layers"]):
            pair = cache.get(i)
            if pair is None:  # Linear attention or a Gemma 4 shared layer.
                lengths.append(None)
                continue
            key, value = pair
            if key.ndim != 4 or key.shape != value.shape:
                raise ValueError(f"Invalid KV shapes at layer {i}: {key.shape}, {value.shape}")
            lengths.append(key.size(2))
        metrics["cache_lengths"] = lengths
        expected: list[int | None] = [end] * cfg["n_layers"]
        producers = cfg["n_layers"] - cfg.get("num_kv_shared_layers", 0)
        for i, kind in enumerate(cfg.get("layer_types", [])):
            if i >= producers or kind == "linear_attention":
                expected[i] = None
            elif kind == "sliding_attention" and type(model).__name__ != "TinyAyaModel":
                # Tiny Aya masks distant keys but retains them.
                expected[i] = min(end, cfg["sliding_window"])
        if lengths != expected:
            raise ValueError(f"KV lengths at position {end}: {lengths} != {expected}")
        if hasattr(cache, "linear_cache"):
            linear = cache.linear_cache
            if not linear.has_previous_state or linear.conv_states[0] is None or linear.recurrent_states[0] is None:
                raise ValueError("Missing Qwen 3.5 convolution or recurrent state")
            metrics["recurrent_shape"] = list(linear.recurrent_states[0].shape)
    return torch.cat(pieces, dim=1)


def _exercise(root: Path, family: _Family, cached: bool, metrics: dict[str, Any]) -> None:
    """Run the selected notebook, and compare both upstream implementations on identical weights."""
    module = _load(root, family, cached)
    cfg = _config(family.name)
    metrics.update(config=cfg | {"dtype": str(cfg["dtype"])}, tokens=list(TOKENS),
                   atol=ATOL, rtol=RTOL)
    model = getattr(module, family.model)(cfg).eval()
    ids = torch.tensor([TOKENS], dtype=torch.long)
    full = _forward(model, ids, cfg["vocab_size"])
    metrics.update(logits_shape=list(full.shape), parameters=sum(p.numel() for p in model.parameters()),
                   max_abs_logit=full.abs().max().item())
    if not cached:
        prefix = _forward(model, ids[:, :PREFILL], cfg["vocab_size"])
        _compare(prefix, full[:, :PREFILL], metrics, "prefix_max_abs_diff")
        return

    cache = module.KVCache(cfg["n_layers"])
    incremental = _decode(model, cache, cfg, ids, metrics)
    _compare(incremental, full, metrics, "max_abs_logit_diff")
    cache.reset()
    model.reset_kv_cache()
    if model.current_pos != 0 or any(cache.get(i) is not None for i in range(cfg["n_layers"])):
        raise ValueError("Cache reset left stale state")
    if hasattr(cache, "linear_cache"):
        linear = cache.linear_cache
        if linear.has_previous_state or any(x is not None for x in linear.conv_states + linear.recurrent_states):
            raise ValueError("Cache reset left stale linear attention state")
    replay = _forward(model, ids[:, :PREFILL], cfg["vocab_size"], cache=cache)
    _compare(replay, full[:, :PREFILL], metrics, "reset_max_abs_diff")

    plain = _load(root, family, False)
    reference = getattr(plain, family.model)(cfg).eval()
    reference.load_state_dict(model.state_dict(), strict=True)
    expected = _forward(reference, ids, cfg["vocab_size"])
    _compare(incremental, expected, metrics, "plain_max_abs_diff")


def run_all(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Return one strict JSON-compatible result per notebook, even when the checkout is missing."""
    start = time.perf_counter()
    checkout = Path(root or os.getenv("FINAL_TODAY_CH5_ROOT") or DEFAULT_ROOT).expanduser()
    problem = None
    try:
        head = _git(checkout, "rev-parse", "HEAD").decode().strip()
        if head != REVISION:
            problem = f"Expected {REVISION}, found {head}"
    except Unsupported as exc:
        problem = str(exc)

    rows: list[dict[str, Any]] = []
    for family in _FAMILIES:
        for cached in ((False, True) if family.suffix else (False,)):
            tick = time.perf_counter()
            source = family.source(cached)
            metrics: dict[str, Any] = {}
            row: dict[str, Any] = {
                "name": source.removeprefix("ch05/").removesuffix(".ipynb"), "source": source,
                "revision": REVISION, "device": "cpu", "seed": SEED, "family": family.name,
                "cached": cached, "metrics": metrics, "error": None, "errors": [],
            }
            try:
                if problem:
                    raise Unsupported(problem)
                with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.inference_mode():
                    torch.default_generator.manual_seed(SEED)
                    _exercise(checkout, family, cached, metrics)
                row["status"] = "passed"
            except Exception as exc:  # One broken reference must not hide the rest of the matrix.
                unsupported = isinstance(exc, Unsupported)
                error = f"{type(exc).__name__}: {exc}"
                row.update(status="unsupported" if unsupported else "failed", error=error, errors=[error])
                LOG.log(logging.WARNING if unsupported else logging.ERROR, "%s: %s", source, error,
                        exc_info=not unsupported)
            rows.append(row)
            LOG.info("%s: %s %.4fs metrics=%s", source, row["status"], time.perf_counter() - tick, metrics)
    LOG.info("Chapter 5: %d notebooks in %.3fs", len(rows), time.perf_counter() - start)
    return rows


def main() -> int:
    """Keep diagnostics off stdout so a caller can consume the JSON directly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Local LLMs-from-scratch Git checkout")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(1)
    results = run_all(args.root)
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(any(row["status"] != "passed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())