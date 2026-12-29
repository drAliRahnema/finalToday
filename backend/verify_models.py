"""Compare local clean-room model logits with HuggingFace Transformers checkpoints.

The script is an optional validation tool for checkpoints that are already present
in the configured local HuggingFace cache. It never downloads weights. Each model
is checked with the same token ids and dtype; results are persisted incrementally
as JSON so an out-of-memory or unsupported architecture does not hide earlier
measurements.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from app import registry
from app.config import PROJECT_DIR
from app.engine.models_scratch import load_model, resolve_model_dir
from app.services import model_registry

LOG = logging.getLogger("finaltoday.verify_models")
TOKEN_IDS = [3838, 220, 17, 10, 17, 28, 18, 271]


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _dtype_for(device: str) -> torch.dtype:
    return torch.bfloat16 if device.startswith("cuda") else torch.float32


@torch.inference_mode()
def _logits_hf(model_id: str, model_dir: Path, device: str, dtype: torch.dtype) -> torch.Tensor:
    """Run the actual HuggingFace implementation on the same token ids."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, local_files_only=True, attn_implementation="eager"
    )
    hf = hf.to(device).eval()
    ids = torch.tensor([TOKEN_IDS], dtype=torch.long, device=device)
    out = hf(input_ids=ids).logits.detach().float().cpu()
    del hf
    _cleanup()
    return out


@torch.inference_mode()
def _logits_ours(model_id: str, device: str, dtype: torch.dtype) -> dict[str, Any]:
    """Run the clean-room engine and release the GPU copy immediately."""
    model, cfg = load_model(model_id, dtype=dtype)
    model = model.to(device).eval()
    ids = torch.tensor([TOKEN_IDS], dtype=torch.long, device=device)
    out = model(ids)["logits"].detach().float().cpu()
    layers = int(model.n_layers)
    context = int(getattr(model, "context_length", cfg.get("context_length", 0)))
    del model
    _cleanup()
    return {"logits": out, "layers": layers, "context_length": context}


def check_model(model_id: str, device: str, dtype_name: str = "auto") -> dict[str, Any]:
    """Return metrics for one cached checkpoint without retaining tensors."""
    start = time.perf_counter()
    row: dict[str, Any] = {
        "model": model_id,
        "device": device,
        "tokens": TOKEN_IDS,
        "status": "failed",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        model_dir = resolve_model_dir(model_id)
        dtype = _dtype_for(device) if dtype_name == "auto" else getattr(torch, dtype_name)
        row["model_dir"] = str(model_dir)
        row["dtype"] = str(dtype).replace("torch.", "")
        hf_logits = _logits_hf(model_id, model_dir, device, dtype)
        ours = _logits_ours(model_id, device, dtype)
        our_logits = ours.pop("logits")
        row.update(ours)
        if hf_logits.shape != our_logits.shape:
            raise ValueError(f"shape mismatch: HF {tuple(hf_logits.shape)} vs engine {tuple(our_logits.shape)}")
        diff = (hf_logits - our_logits).abs()
        last_hf = hf_logits[0, -1].argmax().item()
        last_our = our_logits[0, -1].argmax().item()
        expected_tol = 0.5 if dtype == torch.bfloat16 else 1e-4
        max_abs = float(diff.max().item())
        finite = bool(torch.isfinite(hf_logits).all() and torch.isfinite(our_logits).all())
        same_last = last_hf == last_our
        within_tol = max_abs <= expected_tol
        if not finite or not same_last:
            status = "failed"
        elif within_tol:
            status = "passed"
        else:
            status = "warning"
        row.update(
            shape=list(hf_logits.shape),
            max_abs_diff=max_abs,
            mean_abs_diff=float(diff.mean().item()),
            last_token_hf=last_hf,
            last_token_our=last_our,
            argmax_agreement=float((hf_logits.argmax(-1) == our_logits.argmax(-1)).float().mean().item()),
            tolerance=expected_tol,
            status=status,
        )
        if status == "failed":
            row["error"] = (
                f"parity failed: finite={finite}, max_abs={max_abs}, "
                f"last_token_hf={last_hf}, last_token_our={last_our}"
            )
        elif status == "warning":
            row["warning"] = (
                f"last token matches but max_abs={max_abs} exceeds tolerance={expected_tol}"
            )
        LOG.info("%s %s max_abs=%.6g mean_abs=%.6g argmax=%.3f",
                 status.upper(), model_id, row["max_abs_diff"], row["mean_abs_diff"], row["argmax_agreement"])
    except Exception as exc:  # noqa: BLE001 - report per-model failures in the report
        row["error"] = f"{type(exc).__name__}: {exc}"
        LOG.exception("FAIL %s: %s", model_id, row["error"])
        _cleanup()
    row["elapsed_s"] = round(time.perf_counter() - start, 2)
    return row


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Run validation for the selected cached models and write a report."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", action="extend", default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "final_res" / "model_checks.json")
    args = parser.parse_args(argv)
    ids = list(dict.fromkeys(args.models or [
        mid for mid in registry.MODEL_SPECS if model_registry.is_model_cached(mid)
    ]))
    if not ids:
        LOG.warning("No cached models selected.")
        return 1
    report: dict[str, Any] = {"protocol": "same-token-ids vs Transformers", "checks": []}
    existing: dict[str, dict[str, Any]] = {}
    if args.output.is_file():
        try:
            prior = json.loads(args.output.read_text(encoding="utf-8"))
            existing = {row["model"]: row for row in prior.get("checks", []) if "model" in row}
        except (OSError, ValueError, TypeError):
            LOG.warning("Could not read existing report; replacing it: %s", args.output)
    rc = 0
    for mid in ids:
        row = check_model(mid, args.device, args.dtype)
        existing[mid] = row
        report["checks"] = [existing[k] for k in sorted(existing)]
        if row["status"] == "failed":
            rc = 1
        _atomic_json(args.output, report)
    LOG.info("Report saved: %s (%d checks)", args.output, len(report["checks"]))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
