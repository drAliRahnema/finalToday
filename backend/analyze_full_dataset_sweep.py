"""Build a paired, full-dataset Markdown analysis for the Qwen3 sweep."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.stats import bootstrap_ci, holm_bonferroni, paired_wilcoxon_greater, spearman_rank
from export_results import indexed_documents, rows as validated_rows
from run_experiments import DEFAULTS, _atomic

MODEL_ID = "Qwen/Qwen3-0.6B"
BASELINE = {
    "m": 100,
    "frac": 0.2,
    "sink": 4,
    "max_tokens": 384,
    "batch_units": 16,
    "observation_window": 32,
    "apply_chat_template": True,
}
LEVELS: dict[str, list[Any]] = {
    "m": [2, 12, 48, 100],
    "frac": [0.05, 0.2, 0.8],
    "sink": [0, 4, 8],
    "max_tokens": [32, 384, 512],
    "batch_units": [2, 16, 32],
    "observation_window": [4, 32, 128],
    "apply_chat_template": [True, False],
}
FACTOR_LABELS = {
    "m": "افق آینده m",
    "frac": "سهم نگه‌داری",
    "sink": "توکن‌های آغازین sink",
    "max_tokens": "سقف توکن ورودی",
    "batch_units": "اندازهٔ دستهٔ حذف",
    "observation_window": "پنجرهٔ مشاهدهٔ سیاست‌ها",
    "apply_chat_template": "قالب گفت‌وگوی مدل",
}
CATEGORY_LABELS = {
    "math_cot": "ریاضی و زنجیرهٔ تفکر",
    "mcq": "چندگزینه‌ای",
    "multi_turn": "گفت‌وگوی چندنوبتی",
    "qa_multidoc": "پرسش چندسندی",
    "qa_short": "پرسش کوتاه",
    "synth_kv": "بازیابی کلید-مقدار",
    "synth_niah": "سوزن در انبار کاه",
}
COMPRESSED_METHODS = 24


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _fmt_p(value: float | None) -> str:
    return "—" if value is None else f"{value:.3g}"


def _fmt_level(key: str, value: Any) -> str:
    if key == "frac":
        return f"{float(value) * 100:g}%"
    if key == "apply_chat_template":
        return "روشن" if value else "خاموش"
    return str(value)


def _signature(params: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(params[key] for key in DEFAULTS)


def _load_runs(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    runs: list[dict[str, Any]] = []
    issues: list[str] = []
    for doc in indexed_documents(root):
        if doc.get("params", {}).get("model_id") != MODEL_ID:
            continue
        if doc.get("params", {}).get("task") != "methods":
            continue
        try:
            policy_rows = list(validated_rows(doc))
            if len(policy_rows) != 25:
                raise ValueError(f"expected 25 policy rows, found {len(policy_rows)}")
            result = doc["result"]
            methods = {method["name"]: method for method in result["methods"]}
            compressed = [method for name, method in methods.items() if name != "full_kv"]
            if len(compressed) != COMPRESSED_METHODS:
                raise ValueError(f"expected 24 compressed policies, found {len(compressed)}")
            metric = lambda key: _mean([float(method[key]) for method in compressed if _number(method.get(key)) is not None])
            source = result["prompt"]["source"]
            runs.append({
                "id": doc["id"],
                "profile": doc["profile"],
                "params": doc["params"],
                "controls": {key: doc["params"][key] for key in DEFAULTS},
                "dataset_idx": doc["params"].get("dataset_idx"),
                "category": source.get("category", "unknown"),
                "n": len(result["tokens"]),
                "raw_n": result["prompt"]["raw_length_tokens"],
                "truncated": bool(result["prompt"]["truncated"]),
                "m_eff": result["protocol"]["m_eff"],
                "runtime_s": float(result["runtime_s"]),
                "methods": methods,
                "macro_kl": metric("kl_remove"),
                "macro_nll": metric("delta_nll"),
                "macro_rho": metric("spearman"),
                "macro_jaccard": metric("jaccard"),
                "full_kl": abs(float(methods["full_kv"]["kl_remove"])),
                "full_nll": abs(float(methods["full_kv"]["delta_nll"])),
                "importance_mean": float(result["oracle"]["mean"]),
                "dtype": result["model"]["dtype"],
                "device": result["model"]["device"],
                "provenance": doc["provenance"],
            })
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            issues.append(f"{doc.get('id', 'unknown')}: {exc}")
    return runs, issues


def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    means = lambda key: _mean([item[key] for item in items if item[key] is not None])
    return {
        "n": len(items),
        "macro_kl": means("macro_kl"),
        "macro_nll": means("macro_nll"),
        "macro_rho": means("macro_rho"),
        "macro_jaccard": means("macro_jaccard"),
        "m_eff": means("m_eff"),
        "n_tokens": means("n"),
        "raw_tokens": means("raw_n"),
        "truncated": sum(item["truncated"] for item in items),
        "runtime_s": sum(item["runtime_s"] for item in items),
        "full_kl_max": max((item["full_kl"] for item in items), default=0.0),
        "full_nll_max": max((item["full_nll"] for item in items), default=0.0),
        "importance_mean": means("importance_mean"),
    }


def _method_summary(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names = sorted(items[0]["methods"]) if items else []
    output = []
    for name in names:
        per_run = [item["methods"][name] for item in items]
        output.append({
            "name": name,
            "n": len(per_run),
            "kl": [float(m["kl_remove"]) for m in per_run],
            "nll": [float(m["delta_nll"]) for m in per_run],
            "rho": [float(m["spearman"]) for m in per_run if _number(m.get("spearman")) is not None],
            "jaccard": [float(m["jaccard"]) for m in per_run],
        })

    for row in output:
        row["kl_mean"] = _mean(row["kl"])
        row["nll_mean"] = _mean(row["nll"])
        row["rho_mean"] = _mean(row["rho"])
        row["jaccard_mean"] = _mean(row["jaccard"])
        row["kl_ci"] = bootstrap_ci(row["kl"])
        row["nll_ci"] = bootstrap_ci(row["nll"])
    return output


def _pair_effect(base: list[dict[str, Any]], changed: list[dict[str, Any]], key: str) -> dict[str, Any]:
    baseline_by_idx = {row["dataset_idx"]: row for row in base}
    changed_by_idx = {row["dataset_idx"]: row for row in changed}
    common = sorted(set(baseline_by_idx) & set(changed_by_idx))
    diffs = [changed_by_idx[idx][key] - baseline_by_idx[idx][key] for idx in common]
    if not diffs:
        return {"n": 0, "mean": None, "ci": {"lo": None, "hi": None}, "p": None}
    zeros = [0.0] * len(diffs)
    p_hi = paired_wilcoxon_greater(diffs, zeros)
    p_lo = paired_wilcoxon_greater(zeros, diffs)
    return {
        "n": len(diffs),
        "mean": _mean(diffs),
        "ci": bootstrap_ci(diffs),
        "p": min(1.0, 2.0 * min(p_hi, p_lo)),
    }


def build_report(root: Path) -> str:
    runs, issues = _load_runs(root)
    grouped: dict[tuple[str, tuple[Any, ...]], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[(run["profile"], _signature(run["params"]))].append(run)

    standard = grouped.get(("standard", tuple(BASELINE[key] for key in DEFAULTS)), [])
    baseline = grouped.get(("grid", tuple(BASELINE[key] for key in DEFAULTS)), [])
    expected_ids = set(range(90))
    standard_ids = {row["dataset_idx"] for row in standard}
    baseline_ids = {row["dataset_idx"] for row in baseline}
    grid_groups: list[tuple[str, Any, list[dict[str, Any]]]] = []
    effects: list[dict[str, Any]] = []
    p_kl: dict[str, float] = {}
    p_nll: dict[str, float] = {}

    for factor, levels in LEVELS.items():
        for value in levels:
            controls = dict(BASELINE)
            controls[factor] = value
            items = grouped.get(("grid", tuple(controls[key] for key in DEFAULTS)), [])
            grid_groups.append((factor, value, items))
            if value == BASELINE[factor]:
                continue
            effect = {"factor": factor, "value": value}
            effect["kl"] = _pair_effect(baseline, items, "macro_kl")
            effect["nll"] = _pair_effect(baseline, items, "macro_nll")
            label = f"{factor}={value}"
            if effect["kl"]["p"] is not None:
                p_kl[label] = effect["kl"]["p"]
            if effect["nll"]["p"] is not None:
                p_nll[label] = effect["nll"]["p"]
            effects.append(effect)

    adj_kl = holm_bonferroni(p_kl)
    adj_nll = holm_bonferroni(p_nll)
    for effect in effects:
        label = f"{effect['factor']}={effect['value']}"
        effect["kl"]["p_holm"] = adj_kl.get(label)
        effect["nll"]["p_holm"] = adj_nll.get(label)

    config_summaries = [
        (factor, value, _summarize(items), items)
        for factor, value, items in grid_groups
    ]
    baseline_methods = _method_summary(baseline)
    base_kl_by_name = {row["name"]: row["kl_mean"] for row in baseline_methods if row["kl_mean"] is not None}
    for factor, value, summary, items in config_summaries:
        method_rows = _method_summary(items)
        values = {row["name"]: row["kl_mean"] for row in method_rows if row["kl_mean"] is not None}
        shared = sorted(set(base_kl_by_name) & set(values))
        summary["rank_rho"] = spearman_rank(
            [base_kl_by_name[name] for name in shared], [values[name] for name in shared]
        ) if len(shared) >= 3 else None

    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in baseline:
        categories[row["category"]].append(row)

    standard_match = {row["dataset_idx"]: row for row in standard}
    baseline_match = {row["dataset_idx"]: row for row in baseline}
    consistency_diffs = []
    for idx in sorted(set(standard_match) & set(baseline_match)):
        for name, method in standard_match[idx]["methods"].items():
            other = baseline_match[idx]["methods"].get(name)
            if other:
                consistency_diffs.extend([
                    abs(float(method["kl_remove"]) - float(other["kl_remove"])),
                    abs(float(method["delta_nll"]) - float(other["delta_nll"])),
                ])
    max_consistency_diff = max(consistency_diffs, default=None)

    selected_device = runs[0]["device"] if runs else "نامشخص"
    dtype = runs[0]["dtype"] if runs else "نامشخص"
    provenance = runs[0]["provenance"] if runs else {}
    snapshot = provenance.get("snapshot", "نامشخص")
    code_hash = provenance.get("code_sha256", "نامشخص")
    all_grid = [row for factor, value, rows in grid_groups for row in rows]
    unique_grid_ids = {row["id"] for row in all_grid}
    config_count = len({key for key, items in grouped.items() if key[0] == "grid"})
    truncated = sum(row["truncated"] for row in runs)

    lines = [
        "# تحلیل اجرای کامل دیتاست با Qwen3-0.6B",
        "",
        "> این گزارش از فایل‌های خامِ موفق و اعتبارسنجی‌شده ساخته شده است. اعداد بخش استودیو/شبیه‌سازی در آن دخیل نیستند.",
        "",
        "## طرح اجرا",
        "",
        f"- مدل پایه: `{MODEL_ID}`؛ وزن و توکن‌ساز محلی، dtype `{dtype}`، دستگاه `{selected_device}`.",
        f"- نسخهٔ snapshot ثبت‌شده: `{snapshot}`؛ هش کد اندازه‌گیری: `{code_hash}`.",
        "- دیتاست کامل: شناسه‌های ۰ تا ۸۹؛ آزمون پایه با `m=100`، `frac=20%`، `sink=4`، سقف ۳۸۴ توکن، دستهٔ ۱۶، پنجرهٔ ۳۲ و قالب گفتگو روشن.",
        "- علاوه بر خط پایه، هر عامل جداگانه روی تمام ۹۰ نمونه در همهٔ سطح‌های مجاز این طرح جاروب شده است؛ سایر پارامترها در مقدار پایه ثابت مانده‌اند.",
        "- هر درخواست از نوع `methods` است: داور Future-KL به‌همراه ۲۵ سیاست. در مقایسه‌های سیاستی، `full_kv` خط مبناست و میانگین ۲۴ سیاست فشرده جداگانه گزارش می‌شود.",
        "- این طرح تک‌عاملی اثرهای اصلی را می‌سنجد؛ تعامل میان پارامترها در آن سنجیده نشده است. حاصل‌ضرب کامل کنترل‌ها روی ۹۰ نمونه اجرا نشده است.",
        "",
        "## پوشش و کنترل کیفیت",
        "",
        "| مجموعه | اجراهای معتبر | شناسه‌های دیده‌شده | پوشش ۹۰ نمونه | زمان موتور (ساعت) |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for label, items in (("پایهٔ standard", standard), ("خط پایهٔ grid", baseline)):
        ids = {row["dataset_idx"] for row in items}
        lines.append(
            f"| {label} | {len(items)} | {min(ids) if ids else '—'}–{max(ids) if ids else '—'} | "
            f"{len(ids)}/90 | {_summarize(items)['runtime_s'] / 3600:.2f} |"
        )
    lines.extend([
        f"| جاروب‌های grid (شناسه‌های یکتا) | {len(unique_grid_ids)} | ۰–۸۹ | {len({row['dataset_idx'] for row in all_grid})}/۹۰ در هر سطح | {_summarize(all_grid)['runtime_s'] / 3600:.2f}* |",
        "",
        f"در grid تعداد تنظیم‌های متمایز ثبت‌شده: **{config_count}**؛ هدف طرح ۱۵ تنظیم (خط پایه و سطح‌های تک‌عاملی) است. تعداد کل اجرای موفق مدل: **{len(runs)}**. ورودی‌های بریده‌شده در کل اجراها: **{truncated}**. بیشینهٔ قدرمطلق KL و ΔNLL سیاست `full_kv` در تمام اجراها: **{max((row['full_kl'] for row in runs), default=0.0):.3g}** و **{max((row['full_nll'] for row in runs), default=0.0):.3g}**.",
        f"تطابق اجرای پایهٔ `standard` و خط پایهٔ `grid` روی نمونه‌های مشترک: بیشینهٔ اختلاف در KL/ΔNLL روش‌ها **{_fmt(max_consistency_diff, 8)}** (بر اساس {len(set(standard_match) & set(baseline_match)} نمونهٔ جفت‌شده).",
    ])
    if issues:
        lines.append(f"\n⚠️ ردیف‌های نامعتبر یا ناقص که کنار گذاشته شدند: **{len(issues)}**.")
        lines.extend(f"- `{issue}`" for issue in issues[:10])
    missing_standard = sorted(expected_ids - standard_ids)
    missing_baseline = sorted(expected_ids - baseline_ids)
    if missing_standard or missing_baseline:
        lines.append("\n⚠️ پوشش خط پایه کامل نیست؛ فهرست شناسه‌های جاافتاده:")
        if missing_standard:
            lines.append(f"- standard: {', '.join(map(str, missing_standard))}")
        if missing_baseline:
            lines.append(f"- grid: {', '.join(map(str, missing_baseline))}")

    lines.extend([
        "",
        "## نتیجهٔ تنظیم‌ها",
        "",
        "`KL میانگین` و `ΔNLL میانگین` در این جدول، میانگین ماکرو روی ۲۴ سیاست فشرده و سپس میان ۹۰ نمونه‌اند. اثر جفت‌شده برابر است با مقدار تنظیم‌شده منهای خط پایهٔ grid روی همان شناسه‌های دیتاست؛ مقدار منفی یعنی آسیب کمتر از خط پایه.",
        "",
        "| عامل | سطح | اجرا | m_eff میانگین | ورودی بریده‌شده | KL میانگین | ΔNLL میانگین | ρ میانگین | پایداری رتبه با پایه |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for factor, value, summary, items in config_summaries:
        label = "خط پایه" if value == BASELINE[factor] else FACTOR_LABELS[factor]
        lines.append(
            f"| {label} | `{_fmt_level(factor, value)}` | {summary['n']} | {_fmt(summary['m_eff'], 2)} | "
            f"{summary['truncated']}/{summary['n']} | {_fmt(summary['macro_kl'])} | {_fmt(summary['macro_nll'])} | "
            f"{_fmt(summary['macro_rho'])} | {_fmt(summary.get('rank_rho'), 3)} |"
        )

    lines.extend([
        "",
        "## اثر جفت‌شده با خط پایه",
        "",
        "بازهٔ اطمینان ۹۵٪ با بوت‌استرپ ۱۰۰۰تایی روی اختلاف‌های جفت‌شدهٔ سطح دیتاست محاسبه شده است. مقدار `p_Holm` اصلاح هولم–بونفرونی را برای همهٔ سطح‌های غیربنیادی همان معیار نشان می‌دهد. آزمون ویلکاکسون از تقریب نرمال است؛ به‌دلیل شباهت نمونه‌های مصنوعی درون دسته‌ها، این نتایج را نشانهٔ توصیفی بدانید، نه تعمیم قطعی به پرسش‌های مستقل.",
        "",
        "| عامل | سطح | n جفت | ΔKL ماکرو (۹۵٪ CI) | p_Holm | ΔNLL ماکرو (۹۵٪ CI) | p_Holm |",
        "| --- | --- | ---: | --- | ---: | --- | ---: |",
    ])
    for effect in effects:
        kl, nll = effect["kl"], effect["nll"]
        label = f"{effect['factor']}={effect['value']}"
        kl_ci, nll_ci = kl["ci"], nll["ci"]
        lines.append(
            f"| {FACTOR_LABELS[effect['factor']]} | `{_fmt_level(effect['factor'], effect['value'])}` | {kl['n']} | "
            f"{_fmt(kl['mean'])} [{_fmt(kl_ci.get('lo'))}, {_fmt(kl_ci.get('hi'))}] | {_fmt_p(kl.get('p_holm'))} | "
            f"{_fmt(nll['mean'])} [{_fmt(nll_ci.get('lo'))}, {_fmt(nll_ci.get('hi'))}] | {_fmt_p(nll.get('p_holm'))} |"
        )

    available_effects = [e for e in effects if e["kl"]["mean"] is not None and e["nll"]["mean"] is not None]
    lines.extend(["", "## برداشت از نتایج", ""])
    if available_effects:
        best_kl = min(available_effects, key=lambda e: e["kl"]["mean"])
        worst_kl = max(available_effects, key=lambda e: e["kl"]["mean"])
        best_nll = min(available_effects, key=lambda e: e["nll"]["mean"])
        worst_nll = max(available_effects, key=lambda e: e["nll"]["mean"])
        lines.append(
            f"- بیشترین افت میانگین KL نسبت به پایه در `{best_kl['factor']}={_fmt_level(best_kl['factor'], best_kl['value'])}` دیده شد "
            f"(Δ={_fmt(best_kl['kl']['mean'])}؛ p_Holm={_fmt_p(best_kl['kl'].get('p_holm'))}). "
            f"بیشترین افزایش KL در `{worst_kl['factor']}={_fmt_level(worst_kl['factor'], worst_kl['value'])}` بود "
            f"(Δ={_fmt(worst_kl['kl']['mean'])})."
        )
        lines.append(
            f"- برای ΔNLL، بهترین تغییر `{best_nll['factor']}={_fmt_level(best_nll['factor'], best_nll['value'])}` بود "
            f"(Δ={_fmt(best_nll['nll']['mean'])}؛ p_Holm={_fmt_p(best_nll['nll'].get('p_holm'))})؛ "
            f"بیشترین افزایش در `{worst_nll['factor']}={_fmt_level(worst_nll['factor'], worst_nll['value'])}` بود "
            f"(Δ={_fmt(worst_nll['nll']['mean'])})."
        )
        stable = sorted(
            [(factor, value, summary.get("rank_rho")) for factor, value, summary, _ in config_summaries
             if value != BASELINE[factor] and summary.get("rank_rho") is not None],
            key=lambda row: row[2],
        )
        if stable:
            lines.append(
                f"- کمترین هم‌رتبگی سیاست‌ها با پایه در `{stable[0][0]}={_fmt_level(stable[0][0], stable[0][1])}` بود "
                f"(ρ={_fmt(stable[0][2], 3)}). این سنجه ترتیب میانگین KL روش‌ها را می‌سنجد، نه دقت هر روش به‌تنهایی."
            )
    else:
        lines.append("هنوز هیچ مقایسهٔ جفت‌شدهٔ کاملی با خط پایهٔ grid وجود ندارد؛ پس از تکمیل جاروب، گزارش را دوباره بسازید.")
    lines.append("اثرهای اصلیِ یک‌عاملی، تعامل‌های بین پارامترها را پوشش نمی‌دهند. تفاوت آماری کوچک نیز الزاماً اهمیت عملی ندارد؛ اندازهٔ اثر، فاصلهٔ اطمینان، تعداد نمونه و نتیجهٔ ΔNLL را کنار هم بخوانید.")

    lines.extend([
        "",
        "## خط پایه به تفکیک دسته",
        "",
        "| دسته | تعداد | طول ورودی میانگین | m_eff میانگین | KL ماکرو | ΔNLL ماکرو |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for category, items in sorted(categories.items()):
        summary = _summarize(items)
        lines.append(
            f"| {CATEGORY_LABELS.get(category, category)} (`{category}`) | {len(items)} | {_fmt(summary['n_tokens'], 1)} | "
            f"{_fmt(summary['m_eff'], 1)} | {_fmt(summary['macro_kl'])} | {_fmt(summary['macro_nll'])} |"
        )

    lines.extend([
        "",
        "## جدول سیاست‌ها در خط پایهٔ grid",
        "",
        "`KL` و `ΔNLL` کمتر بهتر است؛ `ρ` و `Jaccard` بیشتر نشان‌دهندهٔ هم‌ترازی/هم‌پوشانی بیشتر با داورند. CIها بوت‌استرپ ۹۵٪ میان ۹۰ نمونه‌اند. `full_kv` برای کنترل صحت گزارش شده و در رتبه‌بندی سیاست‌های فشرده نیست.",
        "",
        "| رتبهٔ KL | سیاست | میانگین KL (۹۵٪ CI) | میانگین ΔNLL (۹۵٪ CI) | ρ میانگین | Jaccard میانگین | n |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ])
    compressive = [row for row in baseline_methods if row["name"] != "full_kv"]
    for rank, row in enumerate(sorted(compressive, key=lambda item: item["kl_mean"] if item["kl_mean"] is not None else math.inf), 1):
        lines.append(
            f"| {rank} | `{row['name']}` | {_fmt(row['kl_mean'])} [{_fmt(row['kl_ci']['lo'])}, {_fmt(row['kl_ci']['hi'])}] | "
            f"{_fmt(row['nll_mean'])} [{_fmt(row['nll_ci']['lo'])}, {_fmt(row['nll_ci']['hi'])}] | "
            f"{_fmt(row['rho_mean'])} | {_fmt(row['jaccard_mean'])} | {row['n']} |"
        )
    full = next((row for row in baseline_methods if row["name"] == "full_kv"), None)
    if full:
        lines.append(
            f"| کنترل | `full_kv` | {_fmt(full['kl_mean'])} [{_fmt(full['kl_ci']['lo'])}, {_fmt(full['kl_ci']['hi'])}] | "
            f"{_fmt(full['nll_mean'])} [{_fmt(full['nll_ci']['lo'])}, {_fmt(full['nll_ci']['hi'])}] | — | {_fmt(full['jaccard_mean'])} | {full['n']} |"
        )

    lines.extend([
        "",
        "## فایل‌ها و بازتولید",
        "",
        f"- فایل‌های خام و نمایهٔ SQLite: `{root}`.",
        f"- جدول ردیفی سیاست‌ها: `{root / 'policies.csv'}`.",
        "- اجرای دوباره/ادامه: `backend/run_full_dataset_sweep.sh` با همان `OUTPUT` و `--resume`؛ مدل پایه با متغیر `MODEL` قابل تغییر است.",
        "- تحلیل این گزارش: `backend/analyze_full_dataset_sweep.py`.",
        "- فایل خام شامل متن ورودی دیتاست است؛ پیش از اشتراک‌گذاری پوشه، محدودیت‌های داده را بررسی کنید.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Experiment output directory")
    parser.add_argument("--report", type=Path, default=None, help="Markdown target (defaults inside --root)")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    target = (args.report or (root / "FULL_DATASET_ANALYSIS.md")).expanduser().resolve()
    report = build_report(root)
    with _atomic(target) as stream:
        stream.write(report)
    print(f"گزارش ذخیره شد: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())