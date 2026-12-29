"""Offline CPU checks of the pinned LLMs-from-scratch examples, not the lab engine."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import os
import subprocess
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch
from torch import nn

REVISION = "656b1a9b5127056133a8730bd94537b0c52ce320"
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "ref" / "LLMs-from-scratch"
LOG = logging.getLogger(__name__)
SEED = 123
PROMPT = (1, 7, 3, 11, 5)
STEPS = 4
ATOL = 1e-5
BASE = {
    "vocab_size": 64, "context_length": 16, "emb_dim": 32, "n_heads": 4,
    "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False,
}
DELTA = "ch04/08_deltanet/README.md"
MUON = "ch05/18_muon/gpt_train_muon.py"
# An explicit manifest keeps missing files visible and the four MHA cases distinct.
CASES: dict[str, dict[str, int]] = {
    "ch04/03_kv-cache/gpt_with_kv_cache.py": {},
    "ch04/03_kv-cache/gpt_with_kv_cache_optimized.py": {"kv_window_size": 16},
    "ch04/04_gqa/gpt_with_kv_gqa.py": {"n_kv_groups": 2},
    "ch04/04_gqa/gpt_with_kv_mha.py": {},
    "ch04/05_mla/gpt_with_kv_mha.py": {},
    "ch04/05_mla/gpt_with_kv_mla.py": {"latent_dim": 8},
    "ch04/06_swa/gpt_with_kv_mha.py": {},
    "ch04/06_swa/gpt_with_kv_swa.py": {"sliding_window_size": 3, "sliding_window_stride": 1},
    "ch04/07_moe/gpt_with_kv_ffn.py": {"hidden_dim": 64},
    "ch04/07_moe/gpt_with_kv_moe.py": {
        "hidden_dim": 64, "num_experts": 4, "num_experts_per_tok": 2,
    },
    DELTA: {},
    "ch04/09_dsa/gpt_with_kv_dsa.py": {"index_n_heads": 4, "index_head_dim": 8, "topk": 3},
    "ch04/10_kv-sharing/gpt_with_kv_mha.py": {},
    "ch04/10_kv-sharing/gpt_with_kv_sharing.py": {"n_kv_producing_layers": 1},
    MUON: {},
}


class Unsupported(Exception):
    """The reference checkout or an upstream capability is unavailable."""


def _git(root: Path, *args: str) -> bytes:
    """Read local Git objects only, including in a partial clone."""
    try:
        return subprocess.check_output(
            ["git", "--no-replace-objects", "--git-dir=.git", *args], cwd=root,
            env={**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"},
            stderr=subprocess.PIPE, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unsupported(f"Cannot read local reference {root} ({args}): {exc}") from exc


def _load(root: Path, source: str) -> ModuleType:
    """Compile verified upstream definitions, excluding CLI, I/O and optional imports."""
    start = time.perf_counter()
    path = root / source
    if not path.is_file():
        raise Unsupported(f"Missing reference: {path}")
    data = path.read_bytes()
    if data != _git(root, "cat-file", "blob", f"{REVISION}:{source}"):
        raise Unsupported(f"Modified reference: {path} differs from {REVISION}")
    text = data.decode("utf-8")
    if source == DELTA:
        text = next(block.split("```", 1)[0] for block in text.split("```python")[1:]
                    if "class GatedDeltaNet(" in block.split("```", 1)[0])

    tree = ast.parse(text, filename=str(path))
    functions = {"l2norm", "calc_kv_bytes_total_deltanet_no_conv", "calc_loss_batch",
                 "create_muon_optimizers"}
    tree.body = [node for node in tree.body if (
        isinstance(node, ast.ClassDef) and node.name != "GPTDatasetV1"
        or isinstance(node, ast.FunctionDef) and node.name in functions
        or isinstance(node, ast.Assign) and isinstance(node.value, ast.List)  # FFN timing lists
    )]
    module = ModuleType(source.removesuffix(".py").replace("/", "."))
    module.__file__ = str(path)
    vars(module).update(nn=nn, torch=torch, F=nn.functional, time=time)
    if source.startswith("ch04/07_moe/"):
        # Upstream times CUDA even for CPU inputs. Disable only its local probe.
        cpu_torch = SimpleNamespace(**vars(torch))
        cpu_torch.cuda = SimpleNamespace(is_available=lambda: False)
        vars(module)["torch"] = cpu_torch
    exec(compile(tree, str(path), "exec"), vars(module))
    LOG.debug("📂 %s: %d definitions in %.4fs", source, len(tree.body), time.perf_counter() - start)
    return module


def _cache(model: nn.Module) -> tuple[int, dict[str, list[int]]]:
    """Return the logical cursor and physical cache shapes, including latent and DSA buffers."""
    position = getattr(model, "current_pos", getattr(model, "ptr_current_pos", None))
    shapes = {key: list(value.shape) for key, value in model.named_buffers()
              if key.rsplit(".", 1)[-1].startswith("cache_")}
    if not isinstance(position, int):
        raise ValueError(f"Missing or invalid model position: {position}")
    return position, shapes


def _decode(model: Any, cached: bool) -> tuple[torch.Tensor, list[int], list[int]]:
    """Generate independently; compare the entire prefill and each new logit vector."""
    model.reset_kv_cache()
    if _cache(model) != (0, {}):
        raise ValueError("reset_kv_cache left a cursor or cache buffers")
    ids = torch.tensor([PROMPT])
    logits: list[torch.Tensor] = []
    tokens: list[int] = []
    positions: list[int] = []
    for step in range(STEPS):
        start = time.perf_counter()
        chunk = ids[:, -1:] if cached and step else ids
        out = model(chunk, use_cache=cached)
        if out.shape != (*chunk.shape, BASE["vocab_size"]) or not torch.isfinite(out).all():
            raise ValueError(f"Invalid logits at step {step}, cached={cached}, shape={out.shape}")
        logits.append(out if not step else out[:, -1:])
        token = out[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(int(token.item()))
        position, buffers = _cache(model)
        if position != (ids.size(1) if cached else 0) or bool(buffers) != cached:
            raise ValueError(f"Unexpected cache at step {step}: {position=}, {buffers=}")
        positions.append(position)
        LOG.debug("cached=%s input=%s argmax=%s position=%d buffers=%s time=%.4fs",
                  cached, chunk.tolist(), tokens[-1], position, buffers, time.perf_counter() - start)
        ids = torch.cat((ids, token), dim=1)
    return torch.cat(logits, dim=1), tokens, positions


@torch.inference_mode()
def _engine_parity(module: ModuleType, cfg: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Use the pinned optimized GPT as an independent scorer for every deletion and policy."""
    import numpy as np
    from .engine.methods import capture_layers, eval_keep_sets_remove, run_methods_on_layers
    from .engine.models_scratch import GPT2Model
    from .engine.oracle import generate_ref, oracle_importance

    ref = module.GPTModel(cfg).float().eval()
    ref.out_head.weight = ref.tok_emb.weight  # GPT2Model ties its input and output weights.
    model = GPT2Model(cfg).eval()
    model.wte.weight.copy_(ref.tok_emb.weight)
    model.wpe.weight.copy_(ref.pos_emb.weight)
    for ours, theirs in zip(model.h, ref.trf_blocks, strict=True):
        ours.attn.c_attn.weight.copy_(torch.cat([a.weight for a in (
            theirs.att.W_query, theirs.att.W_key, theirs.att.W_value)]))
        ours.attn.c_attn.bias.zero_()
        ours.attn.c_proj.load_state_dict(theirs.att.out_proj.state_dict())
        ours.mlp.load_state_dict(theirs.ff.layers.state_dict())
        for dst, src in ((ours.ln_1, theirs.norm1), (ours.ln_2, theirs.norm2)):
            dst.weight.copy_(src.scale)
            dst.bias.copy_(src.shift)
    model.ln_f.weight.copy_(ref.final_norm.scale)
    model.ln_f.bias.copy_(ref.final_norm.shift)
    ids = torch.tensor([[*PROMPT, 6, 9, 2, 13, 8, 10, 4]])
    n = ids.size(1)
    y, steps = generate_ref(model, ids, 3)
    result = oracle_importance(model, ids, y, steps, batch_units=4, return_p_ref=True)
    policies = run_methods_on_layers(capture_layers(model, ids), n, 0.5, sink=2, observation_window=4)
    masks = [p["keep"] for p in policies.values()]
    damage = eval_keep_sets_remove(model, ids, y, result.p_ref, steps, masks, batch_units=4)

    def score(keep: torch.Tensor) -> torch.Tensor:
        # Only remap the absolute position lookup; do not modify upstream attention or cache.
        pos = torch.cat((keep, torch.arange(n, n + steps - 1)))
        cursor = 0

        def lookup(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
            nonlocal cursor
            start = cursor
            cursor += inputs[0].numel()
            return (pos[start:cursor],)

        ref.reset_kv_cache()
        handle = ref.pos_emb.register_forward_pre_hook(lookup)
        try:
            rows = [ref(ids[:, keep], use_cache=True)[:, -1]]
            rows.extend(ref(y[:, i:i+1], use_cache=True)[:, -1] for i in range(steps - 1))
            return torch.cat(rows).double().log_softmax(-1)
        finally:
            handle.remove()

    positions = torch.arange(n)
    base = score(positions)
    torch.testing.assert_close(base.argmax(-1), y[0])
    target = torch.arange(steps), y[0]
    def compare(keep: torch.Tensor) -> tuple[torch.Tensor, float]:
        diff = base - score(keep)
        return (base.exp() * diff).sum(-1), diff[target].mean().item()

    single = torch.stack([compare(positions[positions != i])[0] for i in range(n)]).numpy()
    group = [compare(positions[mask]) for mask in masks]
    errors = {
        "oracle_max_abs": float(np.max(np.abs(single - result.diffs))),
        "policy_kl_max_abs": float(np.max(np.abs([x.mean().item() for x, _ in group] - damage["kl_remove_mean"]))),
        "policy_dnll_max_abs": float(np.max(np.abs([x for _, x in group] - damage["delta_nll_remove"]))),
    }
    metrics["engine"] = {**errors, "methods": list(policies), "deletions": n, "steps": steps}
    if len(policies) != 25 or not all(0 <= e < 5e-5 for e in errors.values()):
        raise ValueError(f"optimized GPT measurement mismatch: {errors}")


@torch.inference_mode()
def _parity(module: ModuleType, options: dict[str, int], metrics: dict[str, Any]) -> None:
    """Run both paths on the same weights and replay from a populated cache."""
    cfg = BASE | options
    model = module.GPTModel(cfg).float().eval()
    metrics.update(config=cfg, prompt=list(PROMPT), steps=STEPS, atol=ATOL)
    LOG.debug("GPTModel(%s) prompt=%s steps=%d", cfg, PROMPT, STEPS)
    try:
        full, expected, _ = _decode(model, False)
        incremental, actual, positions = _decode(model, True)
        delta = (full.double() - incremental.double()).abs().amax(dim=(0, 2))
        metrics.update(
            uncached_tokens=expected, cached_tokens=actual, greedy_match=expected == actual,
            max_abs_logit_diff=delta.max().item(), per_position_max_abs_diff=delta.tolist(),
            cache_positions=positions, cache_shapes=_cache(model)[1],
        )
        replay, repeated, _ = _decode(model, True)
        metrics["reset_match"] = torch.equal(incremental, replay) and repeated == actual
        LOG.debug("max(abs(full - cached))=%g <= %g; %s", delta.max().item(), ATOL, metrics)
        if delta.max().item() > ATOL or expected != actual or not metrics["reset_match"]:
            raise ValueError("Logit, greedy token or reset parity failed; see metrics")
        if "kv_window_size" in options:
            _engine_parity(module, cfg, metrics)
    finally:
        model.reset_kv_cache()


@torch.inference_mode()
def _deltanet(root: Path, metrics: dict[str, Any]) -> None:
    """Exercise the actual README layer and estimator without inventing a cache API."""
    module = _load(root, DELTA)
    estimator = _load(root, "ch04/08_deltanet/plot_memory_estimates_gated_deltanet.py")
    layer = module.GatedDeltaNet(32, 32, dropout=0.0, num_heads=4).float().eval()
    x = torch.randn(1, 8, 32, dtype=torch.float32)
    y = layer(x)
    torch.testing.assert_close(y[:, :5], layer(x[:, :5]), atol=ATOL, rtol=0)
    if not torch.isfinite(y).all() or y.shape != x.shape:
        raise ValueError("Invalid GatedDeltaNet output")
    state_bytes = estimator.calc_kv_bytes_total_deltanet_no_conv(1, 32, 1, 4, 4)
    metrics.update(layer_prefix_match=True, output_shape=list(y.shape), estimated_state_bytes=state_bytes)
    LOG.debug("GatedDeltaNet: %s; state bytes = 1 * 4 * (32 // 4)^2 * 4 = %d", y.shape, state_bytes)
    raise Unsupported("GatedDeltaNet.forward(x) has no persistent cache, reset or GPT logits API")


@torch.enable_grad()
def _muon(root: Path, metrics: dict[str, Any]) -> None:
    """Check both optimizer groups with a single synthetic next-token batch."""
    if not hasattr(torch.optim, "Muon"):
        raise Unsupported("This PyTorch build lacks torch.optim.Muon")
    module = _load(root, MUON)
    model = _load(root, "ch05/18_muon/previous_chapters.py").GPTModel(BASE.copy()).float()
    optimizers = module.create_muon_optimizers(
        model, adamw_learning_rate=0.001, muon_learning_rate=0.01, weight_decay=0.0,
    )
    ids = torch.tensor([PROMPT])
    loss = module.calc_loss_batch(ids[:, :-1], ids[:, 1:], model, "cpu")
    if not torch.isfinite(loss):
        raise ValueError("Non-finite Muon demo loss")
    loss.backward()
    changes: dict[str, float] = {}
    for optimizer in optimizers:
        params = [p for group in optimizer.param_groups for p in group["params"]]
        before = [p.detach().clone() for p in params]
        optimizer.step()
        change = sum((p.detach() - old).abs().sum().item()
                 for p, old in zip(params, before, strict=True))
        if not math.isfinite(change) or change <= 0:
            raise ValueError(f"Invalid {type(optimizer).__name__} update: {change}")
        changes[type(optimizer).__name__] = change
    metrics.update(loss=loss.item(), update_l1=changes, steps=1)
    LOG.debug("input=%s cross_entropy=%g sum(abs(after-before))=%s", PROMPT, loss.item(), changes)
    if changes.keys() != {"Muon", "AdamW"}:
        raise ValueError("Expected separate Muon and AdamW updates")


def run_all(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Return one strict JSON-compatible row per reference, including unavailable cases."""
    start = time.perf_counter()
    root = Path(root or os.getenv("FINAL_TODAY_CH4_ROOT") or DEFAULT_ROOT).expanduser().resolve()
    LOG.info("🔎 %s @ %s, CPU seed=%d", root, REVISION, SEED)
    problem = None
    try:
        head = _git(root, "rev-parse", "HEAD").decode().strip()
        if head != REVISION:
            problem = f"Expected {REVISION}, found {head}"
    except Unsupported as exc:
        problem = str(exc)

    rows: list[dict[str, Any]] = []
    for source, options in CASES.items():
        tick = time.perf_counter()
        metrics: dict[str, Any] = {}
        name = source.removesuffix(".py").removesuffix("/README.md").split("/", 1)[1]
        row: dict[str, Any] = {
            "name": name, "source": source, "revision": REVISION, "device": "cpu", "seed": SEED,
            "status": "passed", "error": None, "metrics": metrics,
        }
        try:
            if problem:
                raise Unsupported(problem)
            with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.inference_mode(False):
                torch.default_generator.manual_seed(SEED)
                if source == DELTA:
                    _deltanet(root, metrics)
                elif source == MUON:
                    _muon(root, metrics)
                else:
                    _parity(_load(root, source), options, metrics)
        except Unsupported as exc:
            row.update(status="unsupported", error=str(exc))
            LOG.warning("⚠ %s: %s", name, exc)
        except Exception as exc:  # Keep the remaining reference cases runnable.
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            LOG.exception("❌ %s", name)
        rows.append(row)
        LOG.info("%d/%d %s: %s (%.4fs)", len(rows), len(CASES), name, row["status"],
                 time.perf_counter() - tick)
    LOG.info("Finished in %.3fs", time.perf_counter() - start)
    return rows


def main() -> int:
    """Print JSON to stdout; keep progress and optional file logging separate."""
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
    rows = run_all(args.root)
    print(json.dumps(rows, allow_nan=False, indent=2))
    return int(any(
        r["status"] == "failed" or (r["status"] == "unsupported" and r["source"] not in (DELTA, MUON))
        for r in rows
    ))


if __name__ == "__main__":
    raise SystemExit(main())