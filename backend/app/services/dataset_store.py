"""Read-only access to the bundled thesis evaluation set (JSONL)."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from ..config import get_settings

_PERSIAN = re.compile(r"[\u0600-\u06FF]")

_cache: Optional[dict[str, Any]] = None


def _load() -> dict[str, Any]:
    global _cache
    if _cache is not None:
        return _cache
    path = get_settings().dataset_path
    items: list[dict[str, Any]] = []
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for pos, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                messages = raw.get("messages") or []
                text = ""
                if messages:
                    text = str(messages[-1].get("content", ""))
                if not text:
                    text = str(raw.get("prompt") or raw.get("text") or raw.get("question") or "")
                raw_idx = raw.get("idx", pos)
                items.append({
                    "id": int(raw_idx) if isinstance(raw_idx, int) else pos,
                    "idx": int(raw_idx) if isinstance(raw_idx, int) else pos,
                    "category": str(raw.get("category") or "general"),
                    "prompt": text,
                    "gold": raw.get("gold"),
                    "language": "fa" if _PERSIAN.search(text) else "en",
                })
    by_id: dict[int, dict[str, Any]] = {}
    for item in items:
        by_id.setdefault(item["id"], item)
    cats: dict[str, int] = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    _cache = {
        "items": items,
        "by_id": by_id,
        "categories": [
            {"name": k, "count": v} for k, v in sorted(cats.items())
        ],
        "source": str(path.name),
    }
    return _cache


def list_items() -> dict[str, Any]:
    data = _load()
    return {
        "items": [_summary(it) for it in data["items"]],
        "categories": data["categories"],
        "count": len(data["items"]),
        "source": data["source"],
    }


def get_item(item_id: int) -> Optional[dict[str, Any]]:
    data = _load()
    it = data["by_id"].get(int(item_id))
    if it is None:
        return None
    out = _summary(it)
    out.update({"prompt": it["prompt"], "gold": it.get("gold")})
    return out


def _summary(it: dict[str, Any]) -> dict[str, Any]:
    prompt = it["prompt"].replace("\n", " ").strip()
    gold = str(it.get("gold") or "").replace("\n", " ").strip()
    return {
        "id": it["id"],
        "idx": it["idx"],
        "category": it["category"],
        "language": it["language"],
        "prompt_chars": len(it["prompt"]),
        "preview": prompt[:150],
        "gold_preview": gold[:80],
    }


def raw_prompt(item_id: int) -> str:
    data = _load()
    it = data["by_id"].get(int(item_id))
    if it is None:
        raise KeyError(f"dataset item {item_id} not found")
    return it["prompt"]
