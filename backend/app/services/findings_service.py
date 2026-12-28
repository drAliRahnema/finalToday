"""Serve the saved four-model experiment results (processed CSVs + report)."""
from __future__ import annotations

import csv
import json
from typing import Any

from ..config import get_settings

_CACHE: dict[str, Any] | None = None


def _read_csv(path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_findings(force: bool = False) -> dict[str, Any]:
    global _CACHE
    if _CACHE is not None and not force:
        return _CACHE
    d = get_settings().findings_dir
    overview = _read_csv(d / "all_models_overview.csv")
    matrix = _read_csv(d / "method_matrix_all_models.csv")
    report_path = d / "گزارش_نهایی_remove_only.md"
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    summaries: dict[str, Any] = {}
    for key in ("qwen3_0_6b", "qwen3_1_7b", "gemma3_270m", "gemma3_1b"):
        p = d / f"{key}_summary.json"
        if p.exists():
            try:
                summaries[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    matrix_columns = list(matrix[0].keys()) if matrix else []
    _CACHE = {
        "available": bool(overview or report),
        "overview": overview,
        "method_matrix": matrix,
        "method_matrix_columns": matrix_columns,
        "report_markdown": report,
        "summaries": summaries,
        "source_dir": str(d),
    }
    return _CACHE


def method_catalog() -> list[dict[str, Any]]:
    """All 25 policies with the thesis' official description/source strings."""
    from .. import registry
    from ..engine.kv_methods import available_methods, get_method

    out = []
    for nm in available_methods():
        meth = get_method(nm)
        group = registry.METHOD_TO_GROUP.get(nm, "baseline")
        gmeta = registry.METHOD_GROUPS[group]
        out.append({
            "name": nm,
            "label_fa": registry.METHOD_LABELS_FA.get(nm, nm),
            "group": group,
            "group_label_fa": gmeta["label_fa"],
            "group_label_en": gmeta["label_en"],
            "group_color": gmeta["color"],
            "source": str(getattr(meth, "source", "") or ""),
            "description": str(getattr(meth, "description", "") or ""),
        })
    return out
