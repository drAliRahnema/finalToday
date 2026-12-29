"""Validate indexed v2 measurements and export tidy per-policy rows without pooling runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Any

from app.engine.methods import METHOD_NAMES, k_budget
from run_experiments import DEFAULT_ROOT, _atomic, _raw

FIELDS = ("id", "profile", "model", "snapshot", "code_sha256", "input_sha256", "dataset_idx",
          "category", "chat_template", "raw_length", "n", "max_tokens", "frac", "sink", "budget",
          "m", "m_eff", "observation_window", "batch_units", "unique_masks", "name", "kept_count",
          "has_scores", "spearman", "kendall", "recall_at_k", "jaccard", "delta_nll", "kl_remove")


def rows(doc: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Reject incompatible schemas, inconsistent targets, missing methods or invalid masks."""
    r = doc["result"]
    p = r["protocol"]
    n, h = len(r["tokens"]), p["m_eff"]
    k = k_budget(n, p["frac"], p["sink"])
    if (doc["status"] != "completed" or r["schema"] != 2 or p["intervention"] != "remove_gap"
            or p["budget"] != k or p["nll_steps"] != h or len(r["continuation"]["ids"]) != h
            or not 1 <= h <= p["horizon_used"] or p["oracle_kept_count"] != k):
        raise ValueError(f"Invalid protocol in {doc['id']}")
    oracle = r["oracle"]
    for token, diffs, score in zip(r["tokens"], oracle["diffs"], oracle["importance"], strict=True):
        if (len(diffs) != h or any(not math.isfinite(x) or x < 0 for x in diffs)
                or not math.isclose(math.fsum(diffs), score) or score != token["importance"]):
            raise ValueError(f"Invalid oracle row in {doc['id']}")
    if r["task"] == "oracle":
        return
    policies = r["methods"]
    if sorted(m["name"] for m in policies) != sorted(METHOD_NAMES):
        raise ValueError(f"Policy set mismatch in {doc['id']}")
    source = r["prompt"]["source"]
    common = dict(id=doc["id"], profile=doc["profile"], model=r["model"]["id"],
                  snapshot=doc["provenance"]["snapshot"], code_sha256=doc["provenance"]["code_sha256"],
                  input_sha256=doc["input_sha256"], category=source.get("category"),
                  chat_template=source["chat_template"], raw_length=r["prompt"]["raw_length_tokens"],
                  n=n, budget=k, m_eff=h, unique_masks=len({tuple(m["keep"]) for m in policies}))
    for method in policies:
        keep = method["keep"]
        expected = n if method["name"] == "full_kv" else k
        if (len(keep) != n or not all(keep[:p["sink"]]) or sum(keep) != expected
                or method["kept_count"] != expected or method["budget"] != k
                or not math.isfinite(method["delta_nll"]) or not math.isfinite(method["kl_remove"])):
            raise ValueError(f"Invalid {method['name']} in {doc['id']}")
        data = doc["params"] | method | common
        yield {field: data[field] for field in FIELDS}


def indexed_documents(root: Path) -> Iterator[dict[str, Any]]:
    """Yield the single indexed file per request, verifying its identity and content."""
    index = (root / "index.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(index, uri=True)) as db:
        for key, digest in db.execute("SELECT id, sha256 FROM runs ORDER BY id"):
            if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                raise ValueError("Invalid run identifier")
            raw = _raw(root, key).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {key}")
            doc = json.loads(raw)
            if doc["id"] != key:
                raise ValueError(f"Run ID mismatch: {key}")
            yield doc


def export(root: Path) -> int:
    """Replace the export only after each indexed file has passed integrity checks."""
    count = 0
    with _atomic(root / "policies.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for doc in indexed_documents(root):
            for record in rows(doc):
                writer.writerow(record)
                count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT, help="Existing result directory")
    root = parser.parse_args().output.resolve()
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(), logging.FileHandler(root / "export.log")])
    start = perf_counter()
    logging.info("Verified and exported %d policy rows to %s in %.2fs", export(root), root, perf_counter() - start)