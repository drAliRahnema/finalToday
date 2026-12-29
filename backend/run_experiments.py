"""اجرای آفلاین آزمایش‌های آزمایشگاه و خواندن خلاصهٔ نتایج ثبت‌شده."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import platform
import random
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator, TextIO

from app import registry
from app.config import BACKEND_DIR, PROJECT_DIR, get_settings
from app.schemas import RunRequest
from app.services import dataset_store

DEFAULT_ROOT = PROJECT_DIR / "final_res"
SEED = 1234
LOG = logging.getLogger("finalToday.experiments")
RUN_FIELDS = ("id", "model", "task", "dataset_idx", "m_eff", "methods", "runtime_s", "profile")
REF_FIELDS = ("name", "status", "error")
DEFAULTS: dict[str, Any] = {"m": 100, "frac": 0.2, "sink": 4, "max_tokens": 384, "batch_units": 16,
            "observation_window": 32, "apply_chat_template": True}
LEVELS = {"m": [2, 12, 48, 100], "frac": [0.05, 0.2, 0.8], "sink": [0, 4, 8],
          "max_tokens": [32, 384, 512], "batch_units": [2, 16, 32],
          "observation_window": [4, 32, 128], "apply_chat_template": [True, False]}
Record = dict[str, Any]
Axes = dict[str, list[Any]]


def _controls() -> Axes:
    s = get_settings()
    return {
        "task": ["oracle", "methods"],
        "m": list(range(1, min(100, s.max_m) + 1)),
        "frac": [i / 100 for i in range(5, 81) if s.min_frac <= i / 100 <= s.max_frac],
        "sink": list(range(min(8, s.max_sink) + 1)),
        "max_tokens": list(range(32, min(512, s.max_prompt_tokens) + 1, 32)),
        "batch_units": list(range(1, min(32, s.max_batch_units) + 1)),
        "observation_window": list(range(4, 129)),
        "apply_chat_template": [True, False],
    }


def _split(values: list[str]) -> list[str]:
    return list(dict.fromkeys(part.strip() for value in values for part in value.split(",")))


def _custom_grid(value: str) -> Axes:
    raw = value if value.lstrip().startswith("{") else Path(value).expanduser().read_text("utf-8")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or not obj:
        raise ValueError("شبکه باید یک شیء غیرخالی باشد.")
    for key, levels in obj.items():
        if key not in {*DEFAULTS, "task", "text"} or not isinstance(levels, list) or not levels:
            raise ValueError(f"نام پارامتر یا فهرست مقادیر معتبر نیست: {key}")
    return obj


def _inputs(profile: str, indices: list[str] | None, texts: list[Any] | None) -> list[int | str]:
    if texts is not None:
        if indices or any(not isinstance(t, str) or not t.strip() or len(t) > 24_000 for t in texts):
            raise ValueError("متن باید غیرخالی، حداکثر ۲۴۰۰۰ نویسه و بدون --indices باشد.")
        return list(dict.fromkeys(texts))
    items = dataset_store.list_items()["items"]
    ids = [row["idx"] for row in items]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("مجموعه‌داده خالی است یا شناسهٔ تکراری دارد.")
    if indices:
        ids = list(dict.fromkeys(int(i) for i in _split(indices)))
    elif profile in ("smoke", "grid"):
        ids = [63 if 63 in ids else max(items, key=lambda row: row["prompt_chars"])["idx"]]
    for idx in ids:
        item = dataset_store.get_item(idx)
        if not item or not item["prompt"].strip():
            raise ValueError(f"نمونهٔ {idx} پیدا نشد یا خالی است.")
    return list(ids)


@dataclass
class Plan:
    profile: str
    models: list[str]
    inputs: list[int | str]
    axes: Axes

    def branches(self) -> Iterator[Axes]:
        for task in self.axes["task"]:
            branch = {**self.axes, "task": [task]}
            if task == "oracle" and self.profile != "exhaustive":
                branch["observation_window"] = [DEFAULTS["observation_window"]]
            yield branch

    @property
    def per_model(self) -> int:
        return len(self.inputs) * sum(math.prod(map(len, b.values())) for b in self.branches())

    def requests(self, model: str) -> Iterator[Record]:
        for item in self.inputs:
            source = {"dataset_idx": item} if isinstance(item, int) else {"text": item}
            for axes in self.branches():
                for values in product(*axes.values()):
                    params = {"model_id": model, **source, **dict(zip(axes, values))}
                    yield RunRequest.model_validate(params, strict=True).model_dump(mode="json")


def _plan(args: argparse.Namespace) -> Plan:
    profile = args.profile
    models = _split(args.models) if args.models else list(registry.MODEL_SPECS)
    unknown = set(models).difference(registry.MODEL_SPECS)
    if not models or unknown:
        raise ValueError(f"شناسهٔ مدل معتبر نیست: {sorted(unknown)}")
    custom = _custom_grid(args.grid_json) if args.grid_json is not None else {}
    inputs = _inputs(profile, args.indices, custom.pop("text", None))
    controls = _controls()
    if not all(controls.values()):
        raise ValueError("محدودیت‌های سرور هیچ ترکیب معتبری باقی نگذاشته‌اند.")
    axes: Axes = {key: [min(controls[key], key=lambda x: abs(x - default))]
                  for key, default in DEFAULTS.items()}
    axes["task"] = ["methods"]
    if profile == "smoke":
        axes.update(m=[2], max_tokens=[32], batch_units=[2])
    elif profile == "exhaustive":
        axes = controls
    elif profile == "grid":
        axes["task"] = controls["task"]
        if args.grid_json is None:
            for key, levels in LEVELS.items():
                axes[key] = [v for v in levels if v in controls[key]] or axes[key]
        axes.update(custom)
    for key, levels in axes.items():
        allowed = controls[key]
        if any(type(v) is not type(allowed[0]) or v not in allowed for v in levels):
            raise ValueError(f"مقدار خارج از گزینه‌های رابط: {key}={levels}")
        axes[key] = list(dict.fromkeys(levels))
    plan = Plan(profile, models, inputs, axes)
    # فقط یک درخواست را پیش از اجرا می‌سنجیم؛ تعداد کل از اندازهٔ محورها به دست می‌آید.
    next(plan.requests(models[0]))
    return plan


def _encode(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _digest(obj: Any) -> str:
    return hashlib.sha256(_encode(obj)).hexdigest()


@contextmanager
def _atomic(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="",
                            delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _save(path: Path, obj: Any) -> str:
    data = _encode(obj)
    with _atomic(path) as stream:
        stream.write(data.decode("utf-8"))
    return hashlib.sha256(data).hexdigest()


def _provenance() -> Record:
    sources = [Path(__file__).resolve(), *sorted((BACKEND_DIR / "app").rglob("*.py"))]
    hashes = {str(p.relative_to(BACKEND_DIR)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sources}
    packages = ("torch", "numpy", "scipy", "transformers", "huggingface_hub", "tokenizers",
                "safetensors", "pydantic", "pydantic-settings")
    return {"format": 1, "code_sha256": _digest(hashes), "app": get_settings().version,
            "python": platform.python_version(), "versions": {p: version(p) for p in packages},
            "seed": SEED}


def _model_version(model: str) -> Record:
    from huggingface_hub import try_to_load_from_cache
    from app.services import model_registry

    hub = get_settings().hf_home / "hub"
    config = try_to_load_from_cache(model, "config.json", hub)
    revision = Path(config).parent.name if isinstance(config, str) else None
    if model == "google/gemma-4-E4B-it":
        local = hub / "gemma-4-E4B-it"
        if (local / "config.json").is_file():
            revision = _digest([(f.name, f.stat().st_size, f.stat().st_mtime_ns)
                                for f in sorted(local.iterdir()) if f.is_file()])
    return {
        "snapshot": revision,
        "spec_sha256": _digest(registry.MODEL_SPECS[model]),
        "device": model_registry.resolve_device(),
        "min_prompt_tokens": get_settings().min_prompt_tokens,
    }


def _raw(root: Path, key: str) -> Path:
    return root / "runs" / key[:2] / f"{key}.json"


def _rows(root: Path, db: sqlite3.Connection) -> Iterator[Record]:
    for key, digest, size, modified, summary in db.execute(
        "SELECT id, sha256, bytes, modified, summary FROM runs ORDER BY rowid"
    ):
        try:
            path = _raw(root, key)
            stat = path.stat()
            if stat.st_size != size or (stat.st_mtime_ns != modified and
                                        hashlib.sha256(path.read_bytes()).hexdigest() != digest):
                continue
            row = json.loads(summary)
            if row["id"] == key and all(k in row for k in RUN_FIELDS):
                yield row
        except (OSError, ValueError, KeyError, TypeError):
            continue


def evidence(root: Path) -> dict:
    """خلاصهٔ نتایج را بدون بارگذاری مدل یا اجرای دوبارهٔ آزمون‌ها بخوان."""
    runs: list[Record] = []
    references: list[Record] = []
    index = root / "index.sqlite3"
    if index.is_file():
        try:
            with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                runs = [{k: row[k] for k in RUN_FIELDS} for row in _rows(root, db)]
        except sqlite3.Error:
            LOG.exception("خواندن نمایهٔ اجراها ممکن نشد.")
    for chapter in (4, 5, "CD"):
        try:
            report = json.loads((root / "references" / f"ch{chapter}.json").read_bytes())
            if _digest(report["checks"]) == report["sha256"]:
                references.extend([{k: row[k] for k in REF_FIELDS} for row in report["checks"]])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {"runs": runs, "references": references}


def _summary(key: str, profile: str, params: Record, result: Record) -> Record:
    from app.services import engine_service

    methods = result.get("methods", [])
    expected = engine_service.METHOD_NAMES if params["task"] == "methods" else []
    if (result["model"]["id"] != params["model_id"] or result["task"] != params["task"]
            or result["prompt"]["source"].get("dataset_idx") != params["dataset_idx"]
            or sorted(m["name"] for m in methods) != sorted(expected)):
        raise ValueError("مدل، ورودی، وظیفه یا فهرست روش‌ها با درخواست تطابق ندارد.")
    m_eff = result["protocol"]["m_eff"]
    runtime = float(result["runtime_s"])
    if type(m_eff) is not int or not 1 <= m_eff <= params["m"] or not 0 <= runtime < math.inf:
        raise ValueError("افق مؤثر یا زمان اندازه‌گیری معتبر نیست.")
    return {"id": key, "profile": profile, "model": params["model_id"], "task": params["task"],
            "dataset_idx": params["dataset_idx"], "m_eff": m_eff, "runtime_s": runtime,
            "methods": len(methods), **{k: params[k] for k in DEFAULTS}}


def _verified(db: sqlite3.Connection, path: Path, header: Record) -> bool:
    entry = db.execute("SELECT sha256, summary FROM runs WHERE id=?", (header["id"],)).fetchone()
    if entry is None:
        return False
    try:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry[0]:
            return False
        doc = json.loads(data)
        return (doc["status"] == "completed" and all(doc[k] == v for k, v in header.items())
                and _summary(header["id"], header["profile"], header["params"], doc["result"])
                == json.loads(entry[1]))
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return False


def _measure(root: Path, db: sqlite3.Connection, profile: str, params: Record,
             provenance: Record, resume: bool) -> str:
    import numpy as np
    import torch
    from app.services import engine_service

    key = _digest([profile, params])
    path = _raw(root, key)
    idx = params["dataset_idx"]
    source = dataset_store.get_item(idx) if idx is not None else params["text"]
    header = {"id": key, "profile": profile, "params": params, "provenance": provenance,
              "input_sha256": _digest(source)}
    if resume and provenance["snapshot"] and _verified(db, path, header):
        LOG.info("نتیجهٔ معتبر قبلی: %s", key)
        return "reused"
    start = time.perf_counter()
    header["started_at"] = datetime.now(timezone.utc).isoformat()

    def progress(fraction: float, stage: str) -> None:
        LOG.info("%s | %5.1f%% | %s | %.2f ثانیه", key[:12], fraction * 100, stage,
                 time.perf_counter() - start)

    try:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        result = engine_service.run_measurement(params, progress)
        summary = _summary(key, profile, params, result)
        sha = _save(path, {**header, "status": "completed", "result": result,
                           "elapsed_s": time.perf_counter() - start})
    except OSError as exc:
        if exc.filename and Path(exc.filename).is_relative_to(root):
            raise
        LOG.exception("خطای خواندن فایل مدل یا داده")
        error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        LOG.exception("خطای اندازه‌گیری %s", key)
        error = f"{type(exc).__name__}: {exc}"
    else:
        stat = path.stat()
        with db:
            db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?)",
                       (key, sha, stat.st_size, stat.st_mtime_ns, _encode(summary).decode()))
        LOG.info("ثبت شد: %s | %.2f ثانیه", path, time.perf_counter() - start)
        return "completed"
    _save(path, {**header, "status": "failed", "error": error,
                 "elapsed_s": time.perf_counter() - start})
    with db:
        db.execute("DELETE FROM runs WHERE id=?", (key,))
    return "failed"


def _execute(root: Path, plan: Plan, ready: list[str], metadata: Record, resume: bool) -> None:
    from app.services import model_registry

    counts = metadata["counts"]
    with closing(sqlite3.connect(root / "index.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, sha256 TEXT, "
                   "bytes INTEGER, modified INTEGER, summary TEXT)")
        try:
            for model in ready:
                provenance = {**metadata["provenance"], **_model_version(model)}
                try:
                    for params in plan.requests(model):
                        LOG.info("درخواست %d از %d | %s", sum(counts.values()) + 1,
                                 metadata["planned"], {k: v for k, v in params.items() if k != "text"})
                        outcome = _measure(root, db, plan.profile, params, provenance, resume)
                        counts[outcome] += 1
                finally:
                    model_registry.unload(model)
        finally:
            with _atomic(root / "summary.csv") as stream:
                writer = csv.DictWriter(stream, fieldnames=[*RUN_FIELDS, *DEFAULTS])
                writer.writeheader()
                writer.writerows(_rows(root, db))


def _references(root: Path, provenance: Record) -> bool:
    from app import reference_ch4, reference_ch5, reference_reasoning

    ok = True
    for chapter, module in ((4, reference_ch4), (5, reference_ch5), ("CD", reference_reasoning)):
        start = time.perf_counter()
        LOG.info("شروع بررسی فصل %s", chapter)
        try:
            rows = module.run_all()
            if not rows:
                raise ValueError("هیچ آزمونی گزارش نشد.")
        except Exception as exc:
            LOG.exception("بررسی فصل %s متوقف شد.", chapter)
            rows = [{"name": f"ch{chapter}", "status": "failed", "error": str(exc)}]
        for row in rows:
            LOG.info("فصل %s | %s | %s | %s", chapter, row["name"], row["status"], row["error"])
            optional = (chapter == 4 and row["status"] == "unsupported"
                        and row.get("source") in (reference_ch4.DELTA, reference_ch4.MUON))
            if row["status"] != "passed" and not optional:
                ok = False
        elapsed = time.perf_counter() - start
        report = {
            "checks": rows,
            "sha256": _digest(rows),
            "provenance": {**provenance, "seed": module.SEED},
            "elapsed_s": elapsed,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        _save(root / "references" / f"ch{chapter}.json", report)
        LOG.info("پایان بررسی فصل %s | %d آزمون | %.2f ثانیه", chapter, len(rows), elapsed)
    return ok


@contextmanager
def _logging(root: Path, dry: bool) -> Iterator[None]:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if not dry:
        root.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(root / "experiments.log", encoding="utf-8"))
    previous = LOG.level
    LOG.setLevel(logging.INFO)
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        LOG.addHandler(handler)
    try:
        yield
    finally:
        for handler in handlers:
            LOG.removeHandler(handler)
            handler.close()
        LOG.setLevel(previous)


def _run(args: argparse.Namespace, plan: Plan | None, dry: bool) -> int:
    start = time.perf_counter()
    root = args.output.expanduser().resolve()
    now = datetime.now(timezone.utc)
    with _logging(root, dry):
        ready: list[str] = []
        blocked: list[Record] = []
        planned = 0
        if plan:
            from app.services import model_registry

            for model in plan.models:
                if model_registry.is_model_cached(model):
                    ready.append(model)
                else:
                    blocked.append({"model": model, "status": "blocked", "reason": "مدل محلی نیست"})
                    LOG.warning("مدل محلی نیست؛ اجرا نمی‌شود: %s", model)
            planned = len(ready) * plan.per_model
            LOG.info("%s | مدل‌های محلی: %s | ورودی: %d | هر مدل: %d | قابل اجرا: %d × %d = %d",
                     plan.profile, ready, len(plan.inputs), plan.per_model, len(ready), plan.per_model, planned)
            if isinstance(plan.inputs[0], int):
                LOG.info("شمارهٔ نمونه‌ها: %s", plan.inputs)
            LOG.info("مقادیر کنترل‌ها: %s", plan.axes)
        if dry:
            if args.profile == "exhaustive" and not args.confirm_exhaustive:
                LOG.warning("برای اجرای کامل باید صریحاً --confirm-exhaustive را وارد کنید.")
            LOG.info("فقط پیش‌نمایش؛ بررسی مرجع: %s | %.2f ثانیه",
                     "فصل‌های چهار و پنج" if args.references else "خیر", time.perf_counter() - start)
            return 0
        manifest = root / "metadata" / f"{now:%Y%m%dT%H%M%S%fZ}.json"
        counts = {"completed": 0, "reused": 0, "failed": 0}
        metadata = {"started_at": now.isoformat(), "provenance": _provenance(), "status": "running",
                    "plan": vars(plan) if plan else None, "ready": ready, "blocked": blocked,
                    "planned": planned, "counts": counts, "resume": args.resume, "references": args.references}
        _save(manifest, metadata)
        try:
            refs_ok = not args.references or _references(root, metadata["provenance"])
            if args.references:
                metadata["references_ok"] = refs_ok
            if plan:
                _execute(root, plan, ready, metadata, args.resume)
            incomplete = bool(counts["failed"] or blocked or not refs_ok)
            metadata["status"] = "incomplete" if incomplete else "completed"
            return int(incomplete)
        finally:
            if metadata["status"] == "running":
                metadata["status"] = "interrupted"
            metadata["elapsed_s"] = time.perf_counter() - start
            _save(manifest, metadata)
            LOG.info("پایان | %s | مدل ناموجود: %d | %.2f ثانیه", counts, len(blocked), metadata["elapsed_s"])


@contextmanager
def _offline() -> Iterator[None]:
    flags = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
    previous = {k: os.environ.get(k) for k in flags}
    os.environ.update(dict.fromkeys(flags, "1"))
    try:
        from huggingface_hub import constants

        # اگر کتابخانه از قبل وارد شده باشد، تغییر محیط به‌تنهایی کافی نیست.
        old = constants.HF_HUB_OFFLINE
        constants.HF_HUB_OFFLINE = True
        try:
            yield
        finally:
            constants.HF_HUB_OFFLINE = old
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("-h", "--help", action="help", help="نمایش راهنما و خروج")
    parser.add_argument("--profile", choices=("smoke", "standard", "grid", "exhaustive"), help="نوع اجرا")
    parser.add_argument("--models", nargs="+", help="شناسهٔ مدل‌ها با فاصله یا ویرگول")
    parser.add_argument("--indices", nargs="+", help="شمارهٔ نمونه‌ها با فاصله یا ویرگول")
    parser.add_argument("--grid-json", help="شیء شبکه یا مسیر فایل آن")
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT, help="پوشهٔ نتایج")
    parser.add_argument("--dry-run", action="store_true", help="فقط نمایش برنامه، بدون نوشتن فایل")
    parser.add_argument("--resume", action="store_true", help="استفاده از نتایج قبلی پس از بررسی")
    parser.add_argument("--references", action="store_true", help="بررسی جداگانهٔ فصل‌های چهار و پنج")
    parser.add_argument("--confirm-exhaustive", action="store_true", help="تأیید صریح اجرای همهٔ ترکیب‌ها")
    args = parser.parse_args(argv)
    if args.grid_json is not None:
        if args.profile not in (None, "grid"):
            parser.error("گزینهٔ --grid-json فقط برای grid است.")
        args.profile = "grid"
    if not args.profile and not args.references:
        args.profile = "smoke"
    if not args.profile and (args.models or args.indices):
        parser.error("برای انتخاب مدل یا نمونه همراه آزمون مرجع، --profile را مشخص کنید.")
    if args.confirm_exhaustive and args.profile != "exhaustive":
        parser.error("تأیید اجرای کامل فقط با --profile exhaustive معتبر است.")
    dry = args.dry_run or (args.profile == "exhaustive" and not args.confirm_exhaustive)
    try:
        plan = _plan(args) if args.profile else None
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    with _offline():
        return _run(args, plan, dry)


if __name__ == "__main__":
    raise SystemExit(main())