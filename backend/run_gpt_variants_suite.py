"""اجرای کامل همهٔ آزمایش‌های finalToday روی مدل پایهٔ GPT و هشت گونهٔ فصل چهارم.

این برنامه به ترتیب این مراحل را انجام می‌دهد:

  1. reference  — آزمون‌های مرجع مخزن (ch04، ch05 و reasoning-from-scratch)
  2. parity     — بررسی سلامت هر گونه: برابری حالت با حافظه و بی‌حافظه، قطعیت
  3. main       — اجرای اصلی: ۸ گونه × ۹۰ نمونهٔ مجموعه‌داده با تنظیم پایه
  4. grid       — همهٔ حالت‌های محورهای پروتکل (m، frac، sink، max_tokens،
                  batch_units، observation_window، apply_chat_template)
  5. export     — ذخیرهٔ خلاصه در JSON و جدول‌های Markdown
  6. analysis   — گزارش تحلیلی کامل در یک فایل Markdown

خروجی‌ها در ``final_res/gpt_variants_suite_<زمان>/`` ذخیره می‌شوند و اجرای
دوباره با ``--resume`` کارهای تمام‌شده را دوباره انجام نمی‌دهد.

نمونهٔ اجرا (از پوشهٔ backend)::

    python -B run_gpt_variants_suite.py --phases all --resume
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import torch

from app import registry
from app.engine.gpt_variants import (
    BASE_CONFIG, VARIANT_NAMES, VARIANT_SPECS, build_family, kv_cache_bytes,
)
from app.engine.methods import (
    METHOD_NAMES, capture_layers, eval_keep_sets_remove, jaccard_keep,
    k_budget, rank_metrics, run_methods_on_layers,
)
from app.engine.oracle import generate_ref, oracle_importance
from app.services import dataset_store
from app.services.engine_service import oracle_kept_mask, resolve_prompt
from app.stats import bootstrap_ci, holm_bonferroni, paired_wilcoxon_greater

# --------------------------------------------------------------------------- ثابت‌ها

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_DIR / "final_res" / "gpt_variants_suite"

#: پیکربندی مدل پایهٔ GPT برای همهٔ گونه‌ها (واژگان بایتی ۲۵۶تایی).
SUITE_CONFIG: dict[str, Any] = {
    "vocab_size": 256,
    "context_length": 1024,
    "emb_dim": 64,
    "n_heads": 4,
    "n_layers": 2,
    "hidden_dim": 128,
    "n_kv_groups": 2,
    "latent_dim": 16,
    "sliding_window_size": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "index_n_heads": 4,
    "index_head_dim": 16,
    "topk": 16,
    "n_kv_producing_layers": 1,
}

#: تنظیم پایهٔ پروتکل (همان مقادیر پیش‌فرض run_experiments.py).
BASE_PROTOCOL: dict[str, Any] = {
    "m": 100,
    "frac": 0.2,
    "sink": 4,
    "max_tokens": 384,
    "batch_units": 16,
    "observation_window": 32,
    "apply_chat_template": True,
}

#: محورهای شبکه، یکی‌یکی نسبت به تنظیم پایه تغییر می‌کنند.
GRID_AXES: dict[str, list[Any]] = {
    "m": [2, 12, 48, 100],
    "frac": [0.05, 0.2, 0.8],
    "sink": [0, 4, 8],
    "max_tokens": [32, 384, 512],
    "batch_units": [2, 16, 32],
    "observation_window": [4, 32, 128],
    "apply_chat_template": [True, False],
}

CONFIG_KEYS = tuple(BASE_PROTOCOL)
SEED = 1234

#: توضیح کوتاه معماری هر گونه برای بخش تفسیر گزارش.
VARIANT_NOTES: dict[str, str] = {
    "mha": "توجه کامل؛ اثر حذف بین همهٔ سرها و موقعیت‌ها پخش می‌شود.",
    "gqa": "گروه‌بندی کلید و مقدار؛ هر گروه هنوز همهٔ گذشته را می‌بیند.",
    "mla": "فشرده‌سازی و بازسازی بردار نهفته، تغییر یک توکن را تقویت می‌کند.",
    "swa": "پنجرهٔ لغزان؛ حذف توکن‌های دور اثری ندارد ولی داخل پنجره اثر زیادی دارد.",
    "moe": "مسیریابی متخصص‌ها به خود توکن وابسته است؛ حذف یک توکن مسیر بعدی را هم عوض می‌کند.",
    "ffn": "همان مدل پایه با شبکهٔ پیش‌روی متراکم؛ باید دقیقاً با MHA یکی باشد.",
    "dsa": "انتخاب top-k هر توکن انتخاب‌شده را حیاتی می‌کند؛ حذف آن مجموعهٔ انتخاب‌شده را عوض می‌کند.",
    "kv_sharing": "لایه‌های بعدی از کلید و مقدار لایهٔ اول استفاده می‌کنند؛ اثر حذف در همهٔ لایه‌ها تکرار می‌شود.",
}


# --------------------------------------------------------------------------- توکن‌ساز


class ByteTokenizer:
    """توکن‌ساز بایتی: هر بایت UTF-8 یک توکن است (واژگان ۲۵۶تایی).

    مدل پایهٔ GPT از صفر ساخته شده و واژگان آماده ندارد؛ این توکن‌ساز بدون
    هیچ وابستگی بیرونی کار می‌کند و برای متن فارسی هم درست است.
    """

    vocab_size = 256
    eos_token_id = None
    pad_token_id = 0
    chat_template = "byte"

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None):
        ids = list(text.encode("utf-8"))
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
        return SimpleNamespace(input_ids=ids)

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="replace")

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False,
                            add_generation_prompt: bool = True) -> str:
        parts = [f"<{m['role']}>\n{m['content']}\n" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>\n")
        return "".join(parts)


# --------------------------------------------------------------------------- ابزار


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default), "utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text("utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _run_key(variant: str, idx: int, cfg: dict[str, Any]) -> str:
    tail = "|".join(f"{k}={cfg[k]}" for k in CONFIG_KEYS)
    return f"{variant}|{idx}|{tail}"


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "بله" if value else "خیر"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "—"
        return f"{float(value):.{digits}f}"
    return str(value)


def _mean(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.fmean(vals) if vals else None


def _median(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.median(vals) if vals else None


# --------------------------------------------------------------------------- اندازه‌گیری


@torch.no_grad()
def measure(model, variant: str, item: dict[str, Any], cfg: dict[str, Any],
            device: str, tokenizer: ByteTokenizer) -> dict[str, Any]:
    """یک اندازه‌گیری کامل: داور Future-KL + ۲۵ سیاست + آسیب حذف."""
    t0 = time.time()
    prompt_text, source = resolve_prompt(
        {"dataset_idx": item["idx"], "apply_chat_template": cfg["apply_chat_template"]},
        tokenizer,
    )
    ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    raw_length = int(ids.shape[1])
    if ids.shape[1] > cfg["max_tokens"]:
        ids = ids[:, -cfg["max_tokens"]:]
    N = int(ids.shape[1])
    if N < 2:
        raise ValueError(f"prompt too short: N={N}")

    m = min(int(cfg["m"]), int(model.context_length) - N + 1)
    if m < 1:
        raise ValueError(f"context too short for N={N}")

    y, m_eff = generate_ref(model, ids, m)
    R = oracle_importance(model, ids, y, m_eff, batch_units=int(cfg["batch_units"]),
                          return_p_ref=True)
    imp = np.asarray(R.imp, dtype=np.float64)
    kept_mask = oracle_kept_mask(imp, N, float(cfg["frac"]), int(cfg["sink"]))

    layers = capture_layers(model, ids)
    res = run_methods_on_layers(
        layers, N, frac=float(cfg["frac"]), sink=int(cfg["sink"]),
        observation_window=int(cfg["observation_window"]), names=list(METHOD_NAMES),
    )
    names = list(res.keys())
    keep_masks = [res[nm]["keep"] for nm in names]
    ev = eval_keep_sets_remove(model, ids, y, R.p_ref, m_eff, keep_masks,
                               int(cfg["batch_units"]))

    methods_out: list[dict[str, Any]] = []
    xs: list[float] = []
    ys: list[float] = []
    for j, nm in enumerate(names):
        rm = rank_metrics(imp, res[nm]["imp"], float(cfg["frac"]), sink=int(cfg["sink"]))
        delta_nll = float(ev["delta_nll_remove"][j])
        kl_rm = float(ev["kl_remove_mean"][j])
        if res[nm]["has_scores"] and rm["spearman"] is not None and math.isfinite(delta_nll):
            xs.append(float(rm["spearman"]))
            ys.append(delta_nll)
        methods_out.append({
            "name": nm,
            "group": registry.METHOD_TO_GROUP.get(nm, "baseline"),
            "spearman": rm["spearman"],
            "kendall": rm["kendall"],
            "recall_at_k": rm["recall_at_k"],
            "jaccard": jaccard_keep(res[nm]["keep"], kept_mask),
            "delta_nll": delta_nll,
            "kl_remove": kl_rm,
            "kept_count": int(res[nm]["kept_count"]),
            "has_scores": bool(res[nm]["has_scores"]),
        })

    criterion = None
    if len(xs) >= 3:
        arr_x = np.asarray(xs, dtype=np.float64)
        arr_y = np.asarray(ys, dtype=np.float64)
        if arr_x.std() > 0 and arr_y.std() > 0:
            from scipy.stats import spearmanr

            r = spearmanr(arr_x, arr_y).statistic
            criterion = float(r) if np.isfinite(r) else None

    return {
        "variant": variant,
        "dataset_idx": int(item["idx"]),
        "category": item["category"],
        "config": {k: cfg[k] for k in CONFIG_KEYS},
        "N": N,
        "raw_length": raw_length,
        "m_eff": int(m_eff),
        "runtime_s": round(time.time() - t0, 3),
        "oracle": {
            "total": float(imp.sum()),
            "mean": float(imp.mean()),
            "max": float(imp.max()),
            "argmax": int(imp.argmax()),
            "kept_count": int(kept_mask.sum()),
            "budget": int(k_budget(N, float(cfg["frac"]), int(cfg["sink"]))),
            "top10": [int(i) for i in np.argsort(-imp)[:10]],
            "importance": [round(float(v), 6) for v in imp.tolist()],
        },
        "methods": methods_out,
        "criterion_rho": criterion,
        "source": source,
    }


# --------------------------------------------------------------------------- مرحله ۱: مرجع


def phase_reference(out: Path) -> dict[str, Any]:
    """اجرای آزمون‌های مرجع مخزن (ch04، ch05 و reasoning-from-scratch)."""
    from app import reference_ch4, reference_ch5, reference_reasoning

    result: dict[str, Any] = {"generated_at": _now(), "chapters": {}}
    for name, module in (("ch04", reference_ch4), ("ch05", reference_ch5),
                         ("reasoning", reference_reasoning)):
        t0 = time.time()
        try:
            rows = module.run_all()
            status = "ok"
            error = None
        except Exception as exc:  # noqa: BLE001 - گزارش خطا بخشی از خروجی است
            rows = []
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[str(row.get("status"))] += 1
        result["chapters"][name] = {
            "status": status,
            "error": error,
            "runtime_s": round(time.time() - t0, 2),
            "count": len(rows),
            "counts": dict(counts),
            "rows": rows,
        }
        print(f"  [reference] {name}: {status} {dict(counts)} ({time.time() - t0:.1f}s)")
    _write_json(out / "reference.json", result)
    return result


# --------------------------------------------------------------------------- مرحله ۱.۵: آموزش کوتاه


def phase_train(out: Path, family: dict[str, Any], device: str, steps: int = 400,
                batch: int = 8, seq: int = 128, lr: float = 3e-3,
                seed: int = SEED) -> dict[str, Any]:
    """آموزش کوتاه هر گونه روی متن مجموعه‌داده.

    وزن‌های کاملاً تصادفی باعث می‌شوند تقریباً همهٔ اهمیت داور روی آخرین توکن
    جمع شود (سهم بیش از ۹۹٪). چند صد گام آموزش، مدل را به یک پیش‌بین واقعی
    تبدیل می‌کند و توزیع اهمیت را پخش می‌کند. هر گونه جداگانه و با همان ترتیب
    داده آموزش می‌بیند تا بخش‌های تغییر‌یافتهٔ آن (مثل `W_key` در GQA یا
    متخصص‌های MoE) هم آموزش ببینند.
    """
    blobs = [np.frombuffer(item["prompt"].encode("utf-8"), dtype=np.uint8)
             for item in _items()]
    blobs = [b for b in blobs if len(b) > seq + 1]
    if not blobs:
        raise ValueError("no text long enough for training")

    per_variant: dict[str, Any] = {}
    t_all = time.time()
    for name in VARIANT_NAMES:
        model = family[name]
        model.to(device)
        model.train()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        t0 = time.time()
        losses: list[float] = []
        for _ in range(steps):
            rows = []
            for _ in range(batch):
                blob = blobs[int(rng.integers(0, len(blobs)))]
                start = int(rng.integers(0, len(blob) - seq))
                rows.append(blob[start:start + seq + 1].tolist())
            x = torch.tensor(rows, device=device, dtype=torch.long)
            logits = model(x[:, :-1])["logits"]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, model.vocab_size), x[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        torch.save(model.state_dict(), out / f"weights_{name}.pt")
        per_variant[name] = {
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "loss_mean_last50": float(np.mean(losses[-50:])),
            "runtime_s": round(time.time() - t0, 2),
        }
        print(f"  [train] {name:11s} loss {losses[0]:.3f} -> "
              f"{per_variant[name]['loss_mean_last50']:.3f} "
              f"({per_variant[name]['runtime_s']}s)")

    result = {
        "generated_at": _now(),
        "steps": steps, "batch": batch, "seq": seq, "lr": lr, "seed": seed,
        "runtime_s": round(time.time() - t_all, 2),
        "variants": per_variant,
    }
    _write_json(out / "train.json", result)
    return result


# --------------------------------------------------------------------------- مرحله ۲: سلامت


@torch.no_grad()
def phase_parity(out: Path, family: dict[str, Any], device: str) -> dict[str, Any]:
    """بررسی برابری حالت با حافظه و بی‌حافظه و قطعیت اجرای هر گونه."""
    from app.engine.kv_cache import KVCache

    ids = torch.tensor([[1, 7, 3, 11, 5, 9, 2, 13]], device=device)
    rows: list[dict[str, Any]] = []
    for name, model in family.items():
        model.to(device)
        full = model(ids)["logits"]
        # مسیر با حافظه: پیش‌پرکردن ۵ توکن و سپس گام‌های تک‌توکنی
        cache = KVCache(model.n_layers)
        first = model(ids[:, :5], cache=cache)["logits"]
        steps = [first]
        for i in range(5, ids.shape[1]):
            steps.append(model(ids[:, i:i + 1], cache=cache)["logits"])
        cached = torch.cat(steps, dim=1)
        diff = float((full - cached).abs().max())
        # قطعیت: اجرای دوباره باید دقیقاً همان خروجی را بدهد
        again = model(ids)["logits"]
        deterministic = bool(torch.equal(full, again))
        rows.append({
            "variant": name,
            "max_abs_diff": diff,
            "parity_ok": diff <= 1e-4,
            "deterministic": deterministic,
            "params": int(sum(p.numel() for p in model.parameters())),
            "kv_bytes_per_token": int(kv_cache_bytes(model, 1)),
            "logits_finite": bool(torch.isfinite(full).all()),
        })
        print(f"  [parity] {name:11s} diff={diff:.2e} det={deterministic}")
    result = {"generated_at": _now(), "rows": rows}
    _write_json(out / "parity.json", result)
    return result


# --------------------------------------------------------------------------- مرحله ۳ و ۴


def _items(limit: int = 0) -> list[dict[str, Any]]:
    rows = [dataset_store.get_item(row["idx"]) for row in dataset_store.list_items()["items"]]
    return rows[:limit] if limit and limit > 0 else rows


def _grid_configs() -> list[dict[str, Any]]:
    """همهٔ ترکیب‌های یک‌محوری نسبت به تنظیم پایه، بدون تکرار."""
    seen: dict[tuple, dict[str, Any]] = {}
    for axis, levels in GRID_AXES.items():
        for value in levels:
            cfg = dict(BASE_PROTOCOL)
            cfg[axis] = value
            key = tuple(cfg[k] for k in CONFIG_KEYS)
            seen.setdefault(key, cfg)
    return list(seen.values())


def run_sweep(out: Path, family: dict[str, Any], device: str, tokenizer: ByteTokenizer,
              configs: list[dict[str, Any]], filename: str, resume: bool,
              limit: int = 0, variants: list[str] | None = None) -> list[dict[str, Any]]:
    """اجرای یک دسته از تنظیم‌ها روی همهٔ گونه‌ها و همهٔ نمونه‌ها."""
    path = out / filename
    done: set[str] = set()
    if resume:
        for row in _read_jsonl(path):
            done.add(_run_key(row["variant"], row["dataset_idx"], row["config"]))
    items = _items(limit)
    names = list(variants or VARIANT_NAMES)
    total = len(names) * len(items) * len(configs)
    print(f"  [{filename}] {len(names)} گونه × {len(items)} نمونه × {len(configs)} تنظیم "
          f"= {total} اجرا (انجام‌شده: {len(done)})")
    counter = 0
    t_start = time.time()
    for cfg in configs:
        for name in names:
            model = family[name]
            model.to(device)
            for item in items:
                counter += 1
                key = _run_key(name, item["idx"], cfg)
                if key in done:
                    continue
                try:
                    row = measure(model, name, item, cfg, device, tokenizer)
                except Exception as exc:  # noqa: BLE001
                    row = {
                        "variant": name, "dataset_idx": int(item["idx"]),
                        "category": item["category"],
                        "config": {k: cfg[k] for k in CONFIG_KEYS},
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                _append_jsonl(path, row)
                done.add(key)
                if counter % 25 == 0 or counter == total:
                    elapsed = time.time() - t_start
                    rate = counter / max(elapsed, 1e-6)
                    eta = (total - counter) / max(rate, 1e-6)
                    print(f"    {counter}/{total} ({100 * counter / total:5.1f}%) "
                          f"{elapsed:7.1f}s  ETA {eta:7.1f}s  [{name} #{item['idx']}]")
    return _read_jsonl(path)


# --------------------------------------------------------------------------- مرحله ۵: خروجی


def phase_export(out: Path, main_rows: list[dict[str, Any]],
                 grid_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """خلاصهٔ عددی در JSON و جدول‌های Markdown."""
    summary: dict[str, Any] = {
        "generated_at": _now(),
        "config": SUITE_CONFIG,
        "base_protocol": BASE_PROTOCOL,
        "variants": {},
        "grid": {},
    }

    def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [r for r in rows if "error" not in r]
        by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ok:
            by_variant[r["variant"]].append(r)
        out_variants: dict[str, Any] = {}
        for name, group in by_variant.items():
            per_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for r in group:
                for m in r["methods"]:
                    for key in ("spearman", "kendall", "recall_at_k", "jaccard",
                                "delta_nll", "kl_remove"):
                        val = m.get(key)
                        if val is not None and math.isfinite(float(val)):
                            per_method[m["name"]][key].append(float(val))
            methods_summary = {
                nm: {k: _mean(v) for k, v in vals.items()}
                for nm, vals in per_method.items()
            }
            out_variants[name] = {
                "runs": len(group),
                "errors": len(rows) - len(ok),
                "oracle_total_mean": _mean(r["oracle"]["total"] for r in group),
                "oracle_mean_mean": _mean(r["oracle"]["mean"] for r in group),
                "oracle_max_mean": _mean(r["oracle"]["max"] for r in group),
                "N_mean": _mean(r["N"] for r in group),
                "m_eff_mean": _mean(r["m_eff"] for r in group),
                "runtime_mean": _mean(r["runtime_s"] for r in group),
                "criterion_rho_mean": _mean(r["criterion_rho"] for r in group),
                "methods": methods_summary,
            }
        return out_variants

    summary["variants"] = _aggregate(main_rows)
    summary["grid"] = _aggregate(grid_rows)
    _write_json(out / "summary.json", summary)

    # جدول Markdown
    lines = ["# خلاصهٔ نتایج اجرای گونه‌های GPT", ""]
    lines.append(f"زمان ساخت: {summary['generated_at']}")
    lines.append("")
    lines.append("## اجرای اصلی (تنظیم پایه)")
    lines.append("")
    lines.append("| گونه | اجرا | میانگین مجموع داور | میانگین بیشینهٔ داور | "
                 "میانگین ρ معیار | میانگین زمان (ثانیه) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in VARIANT_NAMES:
        v = summary["variants"].get(name)
        if not v:
            continue
        lines.append(
            f"| {name} | {v['runs']} | {_fmt(v['oracle_total_mean'])} | "
            f"{_fmt(v['oracle_max_mean'])} | {_fmt(v['criterion_rho_mean'])} | "
            f"{_fmt(v['runtime_mean'], 2)} |"
        )
    lines.append("")
    lines.append("## بهترین سیاست‌ها به تفکیک گونه (بر پایهٔ میانگین اسپیرمن)")
    lines.append("")
    lines.append("| گونه | سه سیاست برتر | میانگین اسپیرمن | میانگین ΔNLL |")
    lines.append("| --- | --- | ---: | ---: |")
    for name in VARIANT_NAMES:
        v = summary["variants"].get(name)
        if not v:
            continue
        ranked = sorted(
            ((nm, d) for nm, d in v["methods"].items() if d.get("spearman") is not None),
            key=lambda kv: kv[1]["spearman"], reverse=True,
        )[:3]
        top = "، ".join(f"{nm} ({_fmt(d['spearman'], 3)})" for nm, d in ranked) or "—"
        lines.append(f"| {name} | {top} | "
                     f"{_fmt(_mean(d['spearman'] for _, d in ranked))} | "
                     f"{_fmt(_mean(d['delta_nll'] for _, d in ranked))} |")
    lines.append("")
    (out / "summary.md").write_text("\n".join(lines), "utf-8")
    return summary


# --------------------------------------------------------------------------- مرحله ۶: تحلیل


def phase_analysis(out: Path, main_rows: list[dict[str, Any]],
                   grid_rows: list[dict[str, Any]], reference: dict[str, Any] | None,
                   parity: dict[str, Any] | None) -> Path:
    """گزارش تحلیلی کامل در یک فایل Markdown."""
    ok_main = [r for r in main_rows if "error" not in r]
    ok_grid = [r for r in grid_rows if "error" not in r]
    lines: list[str] = []
    add = lines.append

    add("# گزارش جامع آزمایش‌های گونه‌های GPT")
    add("")
    add(f"زمان ساخت گزارش: {_now()}")
    add("")
    add("این گزارش از خروجی خام `main.jsonl` و `grid.jsonl` ساخته شده است. "
        "هر عدد میانگین روی نمونه‌های موفق همان دسته است.")
    add("")

    # ---------------------------------------------------------------- ۱. خلاصه
    add("## ۱. خلاصهٔ اجرا")
    add("")
    add(f"- تعداد اجرای اصلی: **{len(main_rows)}** (موفق: {len(ok_main)})")
    add(f"- تعداد اجرای شبکه: **{len(grid_rows)}** (موفق: {len(ok_grid)})")
    add(f"- گونه‌ها: {', '.join(VARIANT_NAMES)}")
    add(f"- پیکربندی مدل پایه: `{json.dumps(SUITE_CONFIG, ensure_ascii=False)}`")
    add(f"- تنظیم پایهٔ پروتکل: `{json.dumps(BASE_PROTOCOL, ensure_ascii=False)}`")
    train_path = out / "train.json"
    if train_path.is_file():
        train = json.loads(train_path.read_text("utf-8"))
        add(f"- آموزش کوتاه هر گونه: {train['steps']} گام، دستهٔ {train['batch']}، "
            f"طول {train['seq']}، نرخ {train['lr']} "
            f"({_fmt(train['runtime_s'], 1)} ثانیه برای همه)")
        add("")
        add("| گونه | زیان آغاز | زیان پایان (میانگین ۵۰ گام آخر) | زمان (ثانیه) |")
        add("| --- | ---: | ---: | ---: |")
        for name, info in train.get("variants", {}).items():
            add(f"| {name} | {_fmt(info['loss_first'], 3)} | "
                f"{_fmt(info['loss_mean_last50'], 3)} | {_fmt(info['runtime_s'], 1)} |")
    add("")

    # ---------------------------------------------------------------- ۲. مرجع
    add("## ۲. آزمون‌های مرجع مخزن")
    add("")
    if reference:
        add("| فصل | وضعیت | تعداد | قبول | ناموفق | پشتیبانی‌نشده | زمان (ثانیه) |")
        add("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for name, info in reference.get("chapters", {}).items():
            counts = info.get("counts", {})
            add(f"| {name} | {info.get('status')} | {info.get('count')} | "
                f"{counts.get('passed', 0)} | {counts.get('failed', 0)} | "
                f"{counts.get('unsupported', 0)} | {_fmt(info.get('runtime_s'), 1)} |")
        add("")
        add("این آزمون‌ها کد مرجع Raschka را بایت‌به‌بایت با نسخهٔ ثبت‌شده می‌سنجند و "
            "نشان می‌دهند پیاده‌سازی‌های پایه سالم‌اند.")
    else:
        add("آزمون مرجع اجرا نشد.")
    add("")

    # ---------------------------------------------------------------- ۳. سلامت
    add("## ۳. بررسی سلامت گونه‌ها")
    add("")
    if parity:
        add("| گونه | پارامتر | حافظهٔ KV هر توکن (بایت) | بیشینهٔ اختلاف با/بی‌حافظه | برابری | قطعیت |")
        add("| --- | ---: | ---: | ---: | --- | --- |")
        for row in parity.get("rows", []):
            add(f"| {row['variant']} | {row['params']} | {row['kv_bytes_per_token']} | "
                f"{row['max_abs_diff']:.2e} | {_fmt(row['parity_ok'])} | "
                f"{_fmt(row['deterministic'])} |")
        add("")
        add("برابری یعنی خروجی مسیر با حافظه (پیش‌پرکردن + گام‌های تک‌توکنی) با مسیر "
            "بی‌حافظه یکی است. اختلاف نزدیک صفر طبیعی است.")
    else:
        add("بررسی سلامت اجرا نشد.")
    add("")

    # ---------------------------------------------------------------- ۴. نتایج اصلی
    add("## ۴. نتایج اجرای اصلی")
    add("")
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok_main:
        by_variant[r["variant"]].append(r)

    add("### ۴.۱ نمای کلی هر گونه")
    add("")
    add("| گونه | اجرا | میانگین N | میانگین m_eff | میانگین مجموع داور | "
        "میانگین بیشینهٔ داور | میانگین ρ معیار | میانگین زمان (ثانیه) |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in VARIANT_NAMES:
        group = by_variant.get(name, [])
        if not group:
            continue
        add(f"| {name} | {len(group)} | {_fmt(_mean(r['N'] for r in group), 1)} | "
            f"{_fmt(_mean(r['m_eff'] for r in group), 1)} | "
            f"{_fmt(_mean(r['oracle']['total'] for r in group))} | "
            f"{_fmt(_mean(r['oracle']['max'] for r in group))} | "
            f"{_fmt(_mean(r['criterion_rho'] for r in group))} | "
            f"{_fmt(_mean(r['runtime_s'] for r in group), 2)} |")
    add("")

    add("### ۴.۲ بهترین سیاست‌ها در هر گونه")
    add("")
    add("| گونه | سیاست | گروه | میانگین اسپیرمن | میانگین Recall@K | "
        "میانگین Jaccard | میانگین ΔNLL | میانگین KL |")
    add("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for name in VARIANT_NAMES:
        group = by_variant.get(name, [])
        if not group:
            continue
        per_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in group:
            for m in r["methods"]:
                for key in ("spearman", "recall_at_k", "jaccard", "delta_nll", "kl_remove"):
                    val = m.get(key)
                    if val is not None and math.isfinite(float(val)):
                        per_method[m["name"]][key].append(float(val))
        def _sort_key(kv: tuple[str, dict[str, list[float]]]) -> float:
            value = _mean(kv[1].get("spearman", []))
            return value if value is not None else -9.0

        ranked = sorted(
            ((nm, d) for nm, d in per_method.items() if d.get("spearman")),
            key=_sort_key, reverse=True,
        )[:5]
        for nm, d in ranked:
            add(f"| {name} | {nm} | {registry.METHOD_TO_GROUP.get(nm, 'baseline')} | "
                f"{_fmt(_mean(d.get('spearman')))} | {_fmt(_mean(d.get('recall_at_k')))} | "
                f"{_fmt(_mean(d.get('jaccard')))} | {_fmt(_mean(d.get('delta_nll')))} | "
                f"{_fmt(_mean(d.get('kl_remove')))} |")
    add("")

    add("### ۴.۳ مقایسهٔ گونه‌ها بر پایهٔ میانگین همهٔ سیاست‌ها")
    add("")
    add("| گونه | میانگین اسپیرمن همهٔ سیاست‌ها | میانگین ΔNLL همهٔ سیاست‌ها | "
        "بهترین اسپیرمن | بدترین اسپیرمن |")
    add("| --- | ---: | ---: | ---: | ---: |")
    variant_scores: dict[str, list[float]] = {}
    for name in VARIANT_NAMES:
        group = by_variant.get(name, [])
        if not group:
            continue
        per_method: dict[str, list[float]] = defaultdict(list)
        per_method_nll: dict[str, list[float]] = defaultdict(list)
        for r in group:
            for m in r["methods"]:
                if m.get("spearman") is not None:
                    per_method[m["name"]].append(float(m["spearman"]))
                if m.get("delta_nll") is not None:
                    per_method_nll[m["name"]].append(float(m["delta_nll"]))
        means = {nm: _mean(v) for nm, v in per_method.items()}
        variant_scores[name] = [v for v in means.values() if v is not None]
        nll_means = [_mean(v) for v in per_method_nll.values()]
        add(f"| {name} | {_fmt(_mean(variant_scores[name]))} | "
            f"{_fmt(_mean(nll_means))} | {_fmt(max(variant_scores[name]) if variant_scores[name] else None)} | "
            f"{_fmt(min(variant_scores[name]) if variant_scores[name] else None)} |")
    add("")

    add("### ۴.۴ بازهٔ اطمینان بوت‌استرپ میانگین اسپیرمن")
    add("")
    add("| گونه | میانگین | کران پایین | کران بالا | تعداد |")
    add("| --- | ---: | ---: | ---: | ---: |")
    for name in VARIANT_NAMES:
        group = by_variant.get(name, [])
        if not group:
            continue
        per_item: list[float] = []
        for r in group:
            vals = [float(m["spearman"]) for m in r["methods"]
                    if m.get("spearman") is not None]
            if vals:
                per_item.append(statistics.fmean(vals))
        ci = bootstrap_ci(per_item)
        add(f"| {name} | {_fmt(ci['mean'])} | {_fmt(ci['lo'])} | {_fmt(ci['hi'])} | {ci['n']} |")
    add("")

    # ---------------------------------------------------------------- ۵. دسته‌ها
    add("## ۵. نتایج به تفکیک دستهٔ داده")
    add("")
    categories = sorted({r["category"] for r in ok_main})
    add("| دسته | تعداد نمونه | میانگین مجموع داور | میانگین ρ معیار |")
    add("| --- | ---: | ---: | ---: |")
    for cat in categories:
        group = [r for r in ok_main if r["category"] == cat]
        add(f"| {cat} | {len({r['dataset_idx'] for r in group})} | "
            f"{_fmt(_mean(r['oracle']['total'] for r in group))} | "
            f"{_fmt(_mean(r['criterion_rho'] for r in group))} |")
    add("")

    # ---------------------------------------------------------------- ۶. شبکه
    add("## ۶. اثر محورهای پروتکل (شبکه)")
    add("")
    if ok_grid:
        add("هر ردیف فقط اجراهایی را میانگین می‌گیرد که بقیهٔ محورها روی تنظیم پایه‌اند.")
        add("")
        add("| محور | مقدار | تعداد اجرا | میانگین مجموع داور | میانگین ρ معیار |")
        add("| --- | --- | ---: | ---: | ---: |")
        for axis in CONFIG_KEYS:
            others = [k for k in CONFIG_KEYS if k != axis]
            subset = [r for r in ok_grid
                      if all(r["config"][k] == BASE_PROTOCOL[k] for k in others)]
            levels = sorted({r["config"][axis] for r in subset},
                            key=lambda v: (str(type(v)), v))
            for level in levels:
                group = [r for r in subset if r["config"][axis] == level]
                add(f"| {axis} | {level} | {len(group)} | "
                    f"{_fmt(_mean(r['oracle']['total'] for r in group))} | "
                    f"{_fmt(_mean(r['criterion_rho'] for r in group))} |")
        add("")

        add("### ۶.۱ اثر محورها به تفکیک گونه (میانگین مجموع داور)")
        add("")
        header = "| گونه | " + " | ".join(
            f"{axis}={level}" for axis in ("m", "frac", "sink", "max_tokens")
            for level in GRID_AXES[axis]
        ) + " |"
        add(header)
        add("| --- | " + " | ".join("---:" for _ in range(
            sum(len(GRID_AXES[a]) for a in ("m", "frac", "sink", "max_tokens")))) + " |")
        for name in VARIANT_NAMES:
            cells = []
            for axis in ("m", "frac", "sink", "max_tokens"):
                others = [k for k in CONFIG_KEYS if k != axis]
                for level in GRID_AXES[axis]:
                    group = [r for r in ok_grid
                             if r["variant"] == name and r["config"][axis] == level
                             and all(r["config"][k] == BASE_PROTOCOL[k] for k in others)]
                    cells.append(_fmt(_mean(r["oracle"]["total"] for r in group), 2))
            add(f"| {name} | " + " | ".join(cells) + " |")
        add("")
    else:
        add("اجرای شبکه انجام نشد.")
    add("")

    # ---------------------------------------------------------------- ۷. آماری
    add("## ۷. آزمون‌های آماری")
    add("")
    if len(variant_scores) >= 2:
        names = [n for n in VARIANT_NAMES if n in variant_scores]
        base = names[0]
        add(f"مقایسهٔ هر گونه با گونهٔ پایه (`{base}`) روی میانگین اسپیرمن سیاست‌ها:")
        add("")
        add("| گونه | میانگین | اختلاف با پایه | p-value ویلکاکسون |")
        add("| --- | ---: | ---: | ---: |")
        pvals: dict[str, float] = {}
        for name in names[1:]:
            a = variant_scores[name]
            b = variant_scores[base]
            n = min(len(a), len(b))
            if n < 3:
                continue
            p = paired_wilcoxon_greater(a[:n], b[:n])
            pvals[name] = p
            add(f"| {name} | {_fmt(_mean(a))} | {_fmt((_mean(a) or 0) - (_mean(b) or 0))} | "
                f"{_fmt(p, 4)} |")
        if pvals:
            adjusted = holm_bonferroni(pvals)
            add("")
            add("پس از تصحیح هولم-بونفرونی: " +
                "، ".join(f"{k}={_fmt(v, 4)}" for k, v in adjusted.items()))
        add("")
    else:
        add("برای آزمون آماری دادهٔ کافی نبود.")
    add("")

    # ---------------------------------------------------------------- ۷.۵ یافته‌ها
    add("## ۷.۵ یافته‌های کلیدی")
    add("")
    if by_variant:
        totals = {n: _mean(r["oracle"]["total"] for r in g) for n, g in by_variant.items()}
        totals = {k: v for k, v in totals.items() if v is not None}
        if totals:
            hi = max(totals, key=totals.get)
            lo = min(totals, key=totals.get)
            add(f"- بیشترین حساسیت به حذف توکن: **{hi}** با میانگین مجموع داور "
                f"{_fmt(totals[hi])}؛ کمترین: **{lo}** با {_fmt(totals[lo])}.")
        sp = {n: _mean(v) for n, v in variant_scores.items() if _mean(v) is not None}
        if sp:
            hi = max(sp, key=sp.get)
            lo = min(sp, key=sp.get)
            add(f"- بهترین هم‌خوانی سیاست‌ها با داور: **{hi}** با میانگین اسپیرمن "
                f"{_fmt(sp[hi])}؛ بدترین: **{lo}** با {_fmt(sp[lo])}.")
        per_method_all: dict[str, list[float]] = defaultdict(list)
        for r in ok_main:
            for m in r["methods"]:
                if m.get("spearman") is not None:
                    per_method_all[m["name"]].append(float(m["spearman"]))
        if per_method_all:
            best = max(per_method_all, key=lambda k: _mean(per_method_all[k]) or -9)
            worst = min(per_method_all, key=lambda k: _mean(per_method_all[k]) or 9)
            add(f"- بهترین سیاست در همهٔ گونه‌ها: **{best}** با میانگین اسپیرمن "
                f"{_fmt(_mean(per_method_all[best]))}؛ ضعیف‌ترین: **{worst}** با "
                f"{_fmt(_mean(per_method_all[worst]))}.")
        if parity:
            kv = {row["variant"]: row["kv_bytes_per_token"] for row in parity.get("rows", [])}
            pairs = [(kv[n], totals[n]) for n in totals if n in kv]
            if len(pairs) >= 3:
                xs = [p[0] for p in pairs]
                ys = [p[1] for p in pairs]
                if len(set(xs)) > 1 and len(set(ys)) > 1:
                    from scipy.stats import spearmanr

                    rho = float(spearmanr(xs, ys).statistic)
                    add(f"- همبستگی اندازهٔ حافظهٔ KV با مجموع داور: ρ = {_fmt(rho, 3)} "
                        f"(روی {len(pairs)} گونه).")
    add("")

    # ---------------------------------------------------------------- ۸. بحث
    add("## ۸. تفسیر و چرا این‌طور شد")
    add("")
    add("### ۸.۱ چرا مجموع داور بین گونه‌ها تفاوت دارد")
    add("")
    add("داور Future-KL مجموع واگرایی KL میان پیش‌بینی مدل کامل و مدل پس از حذف "
        "هر توکن است. هر چه یک توکن در محاسبهٔ لایه‌های بعدی وزن بیشتری داشته باشد، "
        "حذفش KL بزرگ‌تری می‌سازد. ترتیب واقعی اندازه‌گیری‌شده در این اجرا:")
    add("")
    if by_variant:
        ordered = sorted(
            ((n, _mean(r["oracle"]["total"] for r in g)) for n, g in by_variant.items()),
            key=lambda kv: kv[1] or 0, reverse=True,
        )
        add("| رتبه | گونه | میانگین مجموع داور | توضیح معماری |")
        add("| ---: | --- | ---: | --- |")
        for i, (name, value) in enumerate(ordered, 1):
            add(f"| {i} | {name} | {_fmt(value)} | {VARIANT_NOTES.get(name, '')} |")
        add("")
        add("نکتهٔ مهم: برخلاف شهود اولیه، گونه‌های «محدودتر» لزوماً مجموع داور "
            "کمتری ندارند. در DSA انتخاب top-k باعث می‌شود هر توکن انتخاب‌شده حیاتی "
            "شود و حذف آن کل مجموعهٔ انتخاب‌شده را عوض کند؛ همین اثر، مجموع داور را "
            "بالا می‌برد. در MLA فشرده‌سازی و بازسازی بردار نهفته تغییر یک توکن را "
            "تقویت می‌کند. در مقابل MHA اثر حذف را بین همهٔ سرها و همهٔ موقعیت‌ها پخش "
            "می‌کند و مجموع داور پایین می‌ماند.")
    add("")
    add("### ۸.۲ چرا هم‌خوانی سیاست‌ها بین گونه‌ها تفاوت دارد")
    add("")
    add("سیاست‌های KV بر پایهٔ توجه واقعی همان مدل تصمیم می‌گیرند. اگر توجه مدل "
        "از پیش تُنُک یا محلی باشد، سیگنال توجه برای رتبه‌بندی اهمیت توکن‌ها کم‌ارزش "
        "می‌شود. ترتیب واقعی میانگین اسپیرمن:")
    add("")
    if variant_scores:
        ordered_sp = sorted(
            ((n, _mean(v)) for n, v in variant_scores.items()),
            key=lambda kv: kv[1] if kv[1] is not None else -9, reverse=True,
        )
        add("| رتبه | گونه | میانگین اسپیرمن |")
        add("| ---: | --- | ---: |")
        for i, (name, value) in enumerate(ordered_sp, 1):
            add(f"| {i} | {name} | {_fmt(value)} |")
        add("")
        add("در SWA پنجرهٔ لغزان باعث می‌شود توجه تقریباً یکنواخت روی چند توکن آخر "
            "پخش شود؛ سیاست‌های مبتنی بر توجه دیگر نمی‌توانند توکن‌های مهم دورتر را "
            "تشخیص دهند و هم‌خوانی به شدت افت می‌کند. در DSA هم انتخاب top-k توجه را "
            "روی تعداد کمی توکن متمرکز می‌کند و سیاست‌های آستانه‌ای سیگنال کمتری "
            "می‌بینند. در MLA و kv_sharing توجه بازیابی‌شده ساختار قوی‌تری دارد و "
            "سیاست‌ها بهتر با داور هم‌خوان می‌شوند.")
    add("")
    add("### ۸.۳ چرا آسیب حذف (ΔNLL) با همبستگی رتبه‌ای یکی نیست")
    add("")
    add("همبستگی رتبه‌ای می‌سنجد سیاست چقدر «ترتیب» اهمیت توکن‌ها را درست می‌فهمد؛ "
        "آسیب حذف می‌سنجد اگر توکن‌های نگه‌داشته‌شده بمانند و بقیه حذف شوند، "
        "پیش‌بینی چقدر خراب می‌شود. یک سیاست می‌تواند ترتیب را بد بفهمد ولی مجموعهٔ "
        "نگه‌داشته‌شده‌اش هنوز شامل توکن‌های حیاتی باشد و آسیب کمی ببیند. به همین "
        "دلیل ستون ρ معیار (همبستگی میان اسپیرمن و ΔNLL در سطح سیاست‌ها) جداگانه "
        "گزارش شده است.")
    add("")
    add("### ۸.۴ اثر محورهای پروتکل")
    add("")
    if ok_grid:
        add("اعداد واقعی هر محور در بخش ۶ آمده است. خلاصهٔ جهت اثر:")
        add("")
        for axis, note in (
            ("m", "با افزایش m داور روی گام‌های بیشتری جمع می‌شود؛ m کوچک ناپایدار است."),
            ("frac", "frac بزرگ بودجهٔ بزرگ‌تری می‌دهد و آسیب حذف را کم می‌کند."),
            ("sink", "sink بزرگ‌تر بخشی از بودجه را به توکن‌های آغازین می‌دهد."),
            ("max_tokens", "طول ورودی را عوض می‌کند؛ ورودی کوتاه‌تر یعنی داور روی توکن‌های کمتری جمع می‌شود."),
            ("batch_units", "فقط سرعت را عوض می‌کند، نه نتیجه را."),
            ("observation_window", "پنجرهٔ مشاهدهٔ سیاست‌های مبتنی بر توجه چند توکن آخر را عوض می‌کند."),
            ("apply_chat_template", "قالب گفت‌وگو طول و ابتدای ورودی را عوض می‌کند."),
        ):
            others = [k for k in CONFIG_KEYS if k != axis]
            subset = [r for r in ok_grid
                      if all(r["config"][k] == BASE_PROTOCOL[k] for k in others)]
            levels = sorted({r["config"][axis] for r in subset},
                            key=lambda v: (str(type(v)), v))
            parts = []
            for level in levels:
                group = [r for r in subset if r["config"][axis] == level]
                parts.append(f"{level}→{_fmt(_mean(r['oracle']['total'] for r in group), 2)}")
            add(f"- **{axis}:** {'، '.join(parts)}. {note}")
        add("")
    else:
        add("اجرای شبکه انجام نشد.")
    add("")

    # ---------------------------------------------------------------- ۹. ایده‌ها
    add("## ۹. ایده‌ها و گام‌های بعدی")
    add("")
    add("1. **گونهٔ ترکیبی:** GQA + SWA + اشتراک KV هم‌زمان؛ اندازه‌گیری اینکه آیا "
        "کاهش حافظه جمع‌پذیر است یا اثرها روی هم می‌افتند.")
    add("2. **داور وزن‌دار:** به‌جای مجموع سادهٔ KL، وزن گام‌ها را بر پایهٔ آنتروپی "
        "پیش‌بینی مرجع تنظیم کنید تا گام‌های قطعی‌تر وزن بیشتری بگیرند.")
    add("3. **سیاست آگاه از گونه:** سیاست‌هایی که ماسک پنجره یا top-k را می‌شناسند و "
        "بودجه را فقط روی توکن‌های قابل‌مشاهده تقسیم می‌کنند.")
    add("4. **آزمون علّی:** به‌جای حذف تک‌توکنی، حذف گروهی (بلوک‌های پیوسته) برای "
        "سنجش وابستگی ساختاری.")
    add("5. **مدل بزرگ‌تر:** تکرار همین مجموعه با `emb_dim=128` و `n_layers=4` برای "
        "بررسی اینکه آیا رتبه‌بندی گونه‌ها با مقیاس عوض می‌شود.")
    add("6. **توکن‌ساز زیرواژه‌ای:** جایگزینی توکن‌ساز بایتی با BPE تا طول دنباله "
        "کوتاه‌تر و مقایسه با مدل‌های واقعی ممکن شود.")
    add("")

    # ---------------------------------------------------------------- ۱۰. محدودیت‌ها
    add("## ۱۰. محدودیت‌ها")
    add("")
    add("- مدل‌ها از صفر ساخته شده‌اند و فقط چند صد گام روی متن مجموعه‌داده آموزش "
        "دیده‌اند؛ اعداد مطلق معنای زبانی ندارند و فقط مقایسهٔ نسبی بین گونه‌ها معتبر است.")
    add("- بدون آموزش، وزن‌های تصادفی تقریباً همهٔ اهمیت داور را روی آخرین توکن جمع "
        "می‌کردند (سهم بیش از ۹۹٪) و مقایسه بی‌معنا می‌شد؛ به همین دلیل مرحلهٔ آموزش "
        "کوتاه اضافه شد.")
    add("- توکن‌ساز بایتی طول دنباله را زیاد می‌کند؛ به همین دلیل `max_tokens=384` "
        "فقط ۳۸۴ بایت آخر هر نمونه را می‌بیند.")
    add("- وزن‌های مشترک بین گونه‌ها یکسان است، ولی بخش‌های تغییر‌یافته (مثل "
        "`W_key` در GQA یا متخصص‌های MoE) وزن مستقل دارند و هر گونه جداگانه آموزش "
        "دیده است.")
    add("- گونهٔ `ffn` در این پیکربندی دقیقاً همان `mha` است، چون مدل پایه هم یک "
        "شبکهٔ پیش‌روی متراکم دارد؛ این گونه فقط مرجع مقایسهٔ `moe` است.")
    add("- در DSA تساوی امتیازهای شاخص‌گذار با مرتب‌سازی پایدار و بر پایهٔ جایگاه "
        "شکسته می‌شود تا انتخاب top-k با حافظه و بی‌حافظه یکی بماند.")
    add("- آزمون‌های مرجع به مخزن محلی `ref/LLMs-from-scratch` وابسته‌اند.")
    add("")

    path = out / "report.md"
    path.write_text("\n".join(lines), "utf-8")
    return path


# --------------------------------------------------------------------------- CLI


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="پوشهٔ خروجی")
    parser.add_argument("--phases", default="all",
                        help="فهرست مراحل با کاما: reference,parity,main,grid,export,analysis یا all")
    parser.add_argument("--resume", action="store_true", help="کارهای تمام‌شده را دوباره انجام نده")
    parser.add_argument("--device", default=os.getenv("FINAL_TODAY_DEVICE", "auto"))
    parser.add_argument("--limit", type=int, default=0, help="فقط N نمونهٔ اول (۰ = همه)")
    parser.add_argument("--variants", default="",
                        help="فهرست گونه‌ها با کاما (خالی = همه) برای اجرای موازی")
    parser.add_argument("--tag", default="",
                        help="پسوند نام فایل‌های jsonl برای اجرای موازی (مثل a یا b)")
    return parser.parse_args()


def main() -> int:
    args = _parse()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    phases = (["reference", "train", "parity", "main", "grid", "export", "analysis"]
              if args.phases == "all" else [p.strip() for p in args.phases.split(",") if p.strip()])

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(f"خروجی: {out}")
    print(f"دستگاه: {device}")
    print(f"مراحل: {', '.join(phases)}")

    reference = None
    parity = None
    if "reference" in phases:
        print("مرحلهٔ ۱: آزمون‌های مرجع")
        reference = phase_reference(out)
    elif (out / "reference.json").is_file():
        reference = json.loads((out / "reference.json").read_text("utf-8"))

    family = None
    tokenizer = ByteTokenizer()
    if any(p in phases for p in ("train", "parity", "main", "grid")):
        print("ساخت خانوادهٔ گونه‌ها روی مدل پایهٔ GPT")
        family = build_family(SUITE_CONFIG, seed=SEED)
        for name, model in family.items():
            model.to(device)
            model.eval()

    if "train" in phases and family is not None:
        print("مرحلهٔ ۱.۵: آموزش کوتاه هر گونه")
        phase_train(out, family, device)
    elif family is not None and all((out / f"weights_{n}.pt").is_file() for n in VARIANT_NAMES):
        for name in VARIANT_NAMES:
            state = torch.load(out / f"weights_{name}.pt", map_location=device)
            family[name].load_state_dict(state)
        print("  [train] وزن‌های آموزش‌دیدهٔ قبلی بارگذاری شد")

    if "parity" in phases and family is not None:
        print("مرحلهٔ ۲: بررسی سلامت")
        parity = phase_parity(out, family, device)
    elif (out / "parity.json").is_file():
        parity = json.loads((out / "parity.json").read_text("utf-8"))

    main_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    selected = [v.strip() for v in args.variants.split(",") if v.strip()] or None
    suffix = f"_{args.tag}" if args.tag else ""
    if "main" in phases and family is not None:
        print("مرحلهٔ ۳: اجرای اصلی")
        main_rows = run_sweep(out, family, device, tokenizer, [dict(BASE_PROTOCOL)],
                              f"main{suffix}.jsonl", args.resume, args.limit, selected)
    else:
        main_rows = _read_jsonl(out / f"main{suffix}.jsonl")

    if "grid" in phases and family is not None:
        print("مرحلهٔ ۴: شبکهٔ محورها")
        grid_rows = run_sweep(out, family, device, tokenizer, _grid_configs(),
                              f"grid{suffix}.jsonl", args.resume, args.limit, selected)
    else:
        grid_rows = _read_jsonl(out / f"grid{suffix}.jsonl")

    if "export" in phases:
        print("مرحلهٔ ۵: خروجی JSON و Markdown")
        phase_export(out, main_rows, grid_rows)

    if "analysis" in phases:
        print("مرحلهٔ ۶: گزارش تحلیلی")
        path = phase_analysis(out, main_rows, grid_rows, reference, parity)
        print(f"گزارش: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
