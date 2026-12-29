"""Summarize completed protocol-v2 runs stored under final_res.

The script reads the SQLite index and the immutable run files. It does not change
any result and does not contact the network. By default it groups completed
runs by execution profile and model and prints one row per model.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config import PROJECT_DIR
from app.stats import (
    bootstrap_ci,
    budget_order_stability,
    config_fingerprint,
    holm_bonferroni,
    paired_wilcoxon_greater,
)
from export_results import indexed_documents, rows as validated_rows
from run_experiments import DEFAULTS, _atomic


def _group_key(doc: dict[str, Any]) -> tuple[str, ...]:
    """Never combine different profiles, checkpoints, controls or execution environments."""
    params = doc["params"]
    return (doc["profile"], params["model_id"], json.dumps(doc["provenance"], sort_keys=True),
            json.dumps({key: params[key] for key in DEFAULTS}, sort_keys=True),
            doc["result"]["model"]["dtype"], str(doc["result"]["prompt"]["source"]["chat_template"]))


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def _nums(picks: list[dict[str, Any]], key: str, require_scores: bool = False) -> list[float]:
    values: list[float] = []
    for pick in picks:
        if require_scores and not pick.get("has_scores"):
            continue
        value = pick.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            values.append(float(value))
    return values


def _fmt(value: float, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def build(root: Path, profile: str | None) -> list[dict[str, Any]]:
    """Validate before aggregating and discard large token-level arrays immediately."""
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for doc in indexed_documents(root):
        if profile and doc["profile"] != profile:
            continue
        policies = list(validated_rows(doc))
        if not policies:
            continue
        result = doc["result"]
        masks = {tuple(m["keep"]) for m in result["methods"] if m["name"] != "full_kv"}
        grouped[_group_key(doc)].append({
            "summary": policies[0], "masks": len(masks),
            "result": {"model": result["model"], "methods": policies,
                       "importance_mean": result["oracle"]["mean"]},
        })

    rows: list[dict[str, Any]] = []
    for (run_profile, model_id, _, controls, dtype, _), items in sorted(grouped.items()):
        controls_obj = json.loads(controls)
        items.sort(key=lambda r: (r["summary"]["dataset_idx"] is None, r["summary"]["dataset_idx"]))
        first = items[0]["result"]
        method_names = [m["name"] for m in first["methods"]]
        per_item = [{m["name"]: m for m in rec["result"]["methods"]} for rec in items]
        method_stats: list[dict[str, Any]] = []
        for name in method_names:
            picks = [m[name] for m in per_item if name in m]
            kl = _nums(picks, "kl_remove")
            dnll = _nums(picks, "delta_nll")
            spearman = _nums(picks, "spearman", require_scores=True)
            kendall = _nums(picks, "kendall", require_scores=True)
            jaccard = _nums(picks, "jaccard")
            kept = _nums(picks, "kept_count")
            kl_diffs, nll_diffs = [], []
            for rows_by_name in per_item:
                ref = rows_by_name.get("random")
                cur = rows_by_name.get(name)
                if not ref or not cur:
                    continue
                if math.isfinite(cur["kl_remove"]) and math.isfinite(ref["kl_remove"]):
                    kl_diffs.append(float(ref["kl_remove"]) - float(cur["kl_remove"]))
                if math.isfinite(cur["delta_nll"]) and math.isfinite(ref["delta_nll"]):
                    nll_diffs.append(float(ref["delta_nll"]) - float(cur["delta_nll"]))
            kl_vs_random = {'n': len(kl_diffs), 'diff_mean': _mean(kl_diffs),
                            'ci': bootstrap_ci(kl_diffs),
                            'p': paired_wilcoxon_greater(kl_diffs, [0.0] * len(kl_diffs))}
            nll_vs_random = {'n': len(nll_diffs), 'diff_mean': _mean(nll_diffs),
                             'ci': bootstrap_ci(nll_diffs),
                             'p': paired_wilcoxon_greater(nll_diffs, [0.0] * len(nll_diffs))}
            method_stats.append(
                {
                    "name": name,
                    "spearman_n": len(spearman),
                    "kendall_n": len(kendall),
                    "kl_mean": _mean(kl),
                    "nll_mean": _mean(dnll),
                    "spearman_mean": _mean(spearman),
                    "kendall_mean": _mean(kendall),
                    "jaccard_mean": _mean(jaccard),
                    "kept_mean": _mean(kept),
                    "kl_ci": bootstrap_ci(kl),
                    "nll_ci": bootstrap_ci(dnll),
                    "spearman_ci": bootstrap_ci(spearman),
                    "jaccard_ci": bootstrap_ci(jaccard),
                    "kl_vs_random": kl_vs_random,
                    "nll_vs_random": nll_vs_random,
                    "n": len(picks),
                }
            )
        eligible = {m["name"] for m in method_stats if m["name"] not in {"random", "full_kv"}}
        for key in ("kl_vs_random", "nll_vs_random"):
            adjusted = holm_bonferroni({
                m["name"]: m[key]["p"] for m in method_stats if m["name"] in eligible
            })
            for m in method_stats:
                m[key]["p_holm"] = adjusted.get(m["name"])
        summaries = [rec["summary"] for rec in items]
        row = {
            "profile": run_profile, "controls": controls_obj, "dtype": dtype,
            "fingerprint": config_fingerprint(
                model_id, sink=int(controls_obj["sink"]), m=int(controls_obj["m"]),
                budget_percent=round(float(controls_obj["frac"]) * 100.0, 6),
                seed=1234, dtype=dtype,
            ),
            "code_sha256": summaries[0]["code_sha256"], "snapshot": summaries[0]["snapshot"],
            "chat_template": summaries[0]["chat_template"],
            "run_ids": [s["id"] for s in summaries],
            "model": model_id,
            "name": first["model"].get("name"),
            "family": first["model"].get("family"),
            "runs": len(items),
            "items": [rec["summary"].get("dataset_idx") for rec in items],
            "categories": [s["category"] for s in summaries],
            "n_tokens": [s["n"] for s in summaries],
            "m_eff_sum": sum(s["m_eff"] for s in summaries),
            "m_eff": [s["m_eff"] for s in summaries],
            "budgets": [s["budget"] for s in summaries],
            "importance_mean": _mean([rec["result"]["importance_mean"] for rec in items]),
            "distinct_masks": [rec["masks"] for rec in items],
            "full_kl_absmax": max(
                (abs(m["kl_remove"]) for rec in items for m in rec["result"]["methods"] if m["name"] == "full_kv"),
                default=float("nan"),
            ),
            "full_nll_absmax": max(
                (abs(m["delta_nll"]) for rec in items for m in rec["result"]["methods"] if m["name"] == "full_kv"),
                default=float("nan"),
            ),
            "methods": method_stats,
            "best_kl": min(
                (m for m in method_stats if m["name"] != "full_kv" and math.isfinite(m["kl_mean"])),
                key=lambda m: m["kl_mean"],
                default=None,
            ),
            "best_nll": min(
                (m for m in method_stats if m["name"] != "full_kv" and math.isfinite(m["nll_mean"])),
                key=lambda m: m["nll_mean"],
                default=None,
            ),
        }
        rows.append(row)
    return rows


def to_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| مدل و تنظیمات | اجرا | طول ورودی | مجموع گام | بودجه‌ها | میانگین اهمیت توکن | ماسک متمایز | کنترل full_kv (KL / ΔNLL) | کمترین میانگین KL |",
        "| --- | ---: | --- | ---: | --- | ---: | --- | ---: | --- |",
    ]
    for row in rows:
        best = row["best_kl"]
        best_text = f"{best['name']} ({_fmt(best['kl_mean'], 4)})" if best else "—"
        lines.append(
            f"| {row['name']} (`{row['profile']}`, `{json.dumps(row['controls'], sort_keys=True)}`) | {row['runs']} | "
            f"{min(row['n_tokens'])}–{max(row['n_tokens'])} | {row['m_eff_sum']} | "
            f"{', '.join(str(x) for x in sorted(set(row['budgets'])))} | {_fmt(row['importance_mean'])} | "
            f"{min(row['distinct_masks'])}–{max(row['distinct_masks'])} از ۲۴ | "
            f"{row['full_kl_absmax']:.3g} / {row['full_nll_absmax']:.3g} | {best_text} |"
        )
    return "\n".join(lines)


def budget_stability(
    rows: list[dict[str, Any]], base_budget: float = 0.2, metric: str = "spearman_mean"
) -> list[dict[str, Any]]:
    """X5 budget-fraction order stability across summary rows (myTest best practice)."""
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        controls = {key: value for key, value in row["controls"].items() if key != "frac"}
        key = (
            row["profile"], row["model"], row["snapshot"], row["code_sha256"],
            row["dtype"], str(row["chat_template"]), json.dumps(controls, sort_keys=True),
        )
        frac = float(row["controls"]["frac"])
        scores = {
            method["name"]: float(method[metric])
            for method in row["methods"]
            if method.get("spearman_n", 0) > 0
            and isinstance(method.get(metric), (int, float))
            and math.isfinite(method[metric])
        }
        group = groups.setdefault(key, {
            "profile": row["profile"], "model": row["model"], "controls": controls, "scores": {},
        })
        group["scores"][frac] = scores
    out: list[dict[str, Any]] = []
    for group in groups.values():
        if len(group["scores"]) < 2:
            continue
        result = budget_order_stability(group["scores"], base_budget=base_budget)
        result.update({"profile": group["profile"], "model": group["model"], "controls": group["controls"]})
        out.append(result)
    return sorted(out, key=lambda item: (item["profile"], item["model"], json.dumps(item["controls"], sort_keys=True)))


def to_x5_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| مدل و تنظیمات | بودجهٔ پایه | بودجه‌ها و ρ ترتیب | میانهٔ ρ |",
        "| --- | ---: | --- | ---: |",
    ]
    for row in rows:
        detail = ", ".join(
            f"{item['budget_percent']:g}%: {item['spearman_order_vs_base']:.3f}"
            for item in row["by_budget"]
        )
        lines.append(
            f"| {row['model']} (`{row['profile']}`, `{json.dumps(row['controls'], sort_keys=True)}`) | "
            f"{row['budget_percent']:g}% | {detail} | {row['mean_order_stability_rho']:.3f} |"
        )
    return "\n".join(lines)


def _finite(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def write_method_csv(rows: list[dict[str, Any]], target: Path) -> None:
    fields = ("profile", "model", "snapshot", "code_sha256", "dtype", "chat_template")
    metrics = ("kl_mean", "nll_mean", "spearman_mean", "kendall_mean", "jaccard_mean", "kept_mean")
    extras = (
        "kl_ci_lo", "kl_ci_hi", "nll_ci_lo", "nll_ci_hi",
        "spearman_ci_lo", "spearman_ci_hi", "jaccard_ci_lo", "jaccard_ci_hi",
        "kl_vs_random_diff_mean", "kl_vs_random_ci_lo", "kl_vs_random_ci_hi", "kl_vs_random_p_holm",
        "nll_vs_random_diff_mean", "nll_vs_random_ci_lo", "nll_vs_random_ci_hi", "nll_vs_random_p_holm",
    )
    with _atomic(target) as handle:
        writer = csv.writer(handle)
        writer.writerow([*fields, *DEFAULTS, "method", "runs", "spearman_n", "kendall_n", *metrics, *extras])
        for row in rows:
            for method in row["methods"]:
                flat = {
                    "kl_ci_lo": method["kl_ci"]["lo"], "kl_ci_hi": method["kl_ci"]["hi"],
                    "nll_ci_lo": method["nll_ci"]["lo"], "nll_ci_hi": method["nll_ci"]["hi"],
                    "spearman_ci_lo": method["spearman_ci"]["lo"],
                    "spearman_ci_hi": method["spearman_ci"]["hi"],
                    "jaccard_ci_lo": method["jaccard_ci"]["lo"],
                    "jaccard_ci_hi": method["jaccard_ci"]["hi"],
                    "kl_vs_random_diff_mean": method["kl_vs_random"]["diff_mean"],
                    "kl_vs_random_ci_lo": method["kl_vs_random"]["ci"]["lo"],
                    "kl_vs_random_ci_hi": method["kl_vs_random"]["ci"]["hi"],
                    "kl_vs_random_p_holm": method["kl_vs_random"]["p_holm"],
                    "nll_vs_random_diff_mean": method["nll_vs_random"]["diff_mean"],
                    "nll_vs_random_ci_lo": method["nll_vs_random"]["ci"]["lo"],
                    "nll_vs_random_ci_hi": method["nll_vs_random"]["ci"]["hi"],
                    "nll_vs_random_p_holm": method["nll_vs_random"]["p_holm"],
                }
                writer.writerow([*(row[k] for k in fields), *(row["controls"][k] for k in DEFAULTS),
                                 method["name"], method["n"], method["spearman_n"], method["kendall_n"],
                                 *(_finite(method[k]) for k in metrics),
                                 *(_finite(flat[k]) for k in extras)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_DIR / "final_res")
    parser.add_argument("--profile", default="standard", help="Use 'all' to list all profiles separately")
    parser.add_argument("--markdown", action="store_true", help="Print a Markdown summary table")
    parser.add_argument("--json", action="store_true", help="Print the full summary as JSON")
    parser.add_argument("--x5", action="store_true", help="X5 budget-fraction method-order stability")
    parser.add_argument("--csv", type=Path, default=None, help="Write per-method statistics CSV")
    args = parser.parse_args(argv)

    profile = None if args.profile == "all" else args.profile
    rows = build(args.root, profile)
    if not rows:
        return 1
    if args.csv:
        write_method_csv(rows, args.csv)
    stability = budget_stability(rows) if args.x5 else None
    if args.x5:
        if args.json:
            print(json.dumps({"budget_stability": stability}, ensure_ascii=False, indent=2, allow_nan=False, default=str))
        else:
            print(to_x5_markdown(stability or []))
        return 0 if stability else 1
    if args.json:
        def safe(value: Any) -> Any:
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {key: safe(item) for key, item in value.items()}
            if isinstance(value, list):
                return [safe(item) for item in value]
            return value

        print(json.dumps(safe(rows), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(to_markdown(rows))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
