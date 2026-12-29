"""Inspect local model snapshots and explicitly prepare missing inference files."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import huggingface_hub

from app import registry
from app.config import get_settings
from app.engine.models_scratch import resolve_model_dir

# Hub globs can cross directory boundaries. Match only root-level inference files.
_NUMBER = "[0-9]" * 5
ALLOW_PATTERNS = [
    "model.safetensors",
    "model.safetensors.index.json",
    f"model-{_NUMBER}-of-{_NUMBER}.safetensors",
    f"model.safetensors-{_NUMBER}-of-{_NUMBER}.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # Never echo untrusted arguments (e.g. a mistakenly supplied credential).
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. See --help; credentials belong only in HF_TOKEN.\n")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="Check local status only (default).")
    action.add_argument("--dry-run", action="store_true", help="Query Hub sizes without fetching files.")
    action.add_argument("--download", action="store_true", help="Preflight, then fetch missing snapshots.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+", action="extend", metavar="ID",
                           help="Registered IDs separated by spaces or commas.")
    selection.add_argument("--all", action="store_true", help="Select all registered models.")
    args = parser.parse_args(argv)
    if (args.download or args.dry_run) and not (args.models or args.all):
        parser.exit(2, "Hub access requires --models ID [...] or --all.\n")
    if args.models:
        args.models = list(dict.fromkeys(part.strip() for arg in args.models for part in arg.split(",")))
        if any(mid not in registry.MODEL_SPECS for mid in args.models):
            parser.exit(2, "Unknown model ID. Use --list to see registered IDs.\n")
    else:
        args.models = list(registry.MODEL_SPECS)
    return args


def _is_local(model_id: str) -> bool:
    try:
        resolve_model_dir(model_id)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # Missing files and malformed checkpoint indexes both need attention.
        return False
    return True


def _preflight(model_id: str, cache: Path, token: str | bool) -> tuple[str, int]:
    """Return the checked revision and bytes not already in the shared cache."""
    files = huggingface_hub.snapshot_download(
        repo_id=model_id, cache_dir=cache, token=token, allow_patterns=ALLOW_PATTERNS, dry_run=True,
    )
    revisions = {file.commit_hash for file in files}
    if len(revisions) != 1 or not (revision := revisions.pop()):
        raise ValueError("Missing or inconsistent revision")
    names = {file.filename for file in files}
    if "config.json" not in names or not names.intersection({"tokenizer.json", "tokenizer.model"}):
        raise ValueError("Missing configuration or tokenizer")
    if "model.safetensors.index.json" in names:
        if not any(name.endswith(".safetensors") and name != "model.safetensors" for name in names):
            raise ValueError("Missing checkpoint shards")
    elif "model.safetensors" not in names:
        raise ValueError("Missing checkpoint")
    size = 0
    for file in files:
        if file.will_download:
            if file.file_size is None or file.file_size < 0:
                raise ValueError("Unknown download size")
            size += file.file_size
    return revision, size


def main(argv: Sequence[str] | None = None) -> int:
    """List offline by default; only explicitly selected missing models may use the Hub."""
    args = _arguments(argv)
    missing: list[str] = []
    for mid in args.models:
        local = _is_local(mid)
        print(f"{mid}: {'local' if local else 'missing or incomplete'}")
        if not local:
            missing.append(mid)
    if not (args.download or args.dry_run) or not missing:
        return 0

    cache = get_settings().hf_home / "hub"
    # None would let the Hub use another user's persisted credentials.
    token = os.environ.get("HF_TOKEN", "").strip() or False
    plans: dict[str, str] = {}
    total = 0
    failed = False
    for mid in missing:
        try:
            revision, size = _preflight(mid, cache, token)
        except Exception:
            # Hub errors may contain signed URLs, headers, or other sensitive data.
            print(f"{mid}: preflight failed; check access, file layout, sizes and Hub dry_run support.",
                  file=sys.stderr)
            failed = True
            continue
        plans[mid] = revision
        total += size
        print(f"{mid}: {size} bytes ({size / 2**30:.2f} GiB) to download")
    print(f"Planned total: {total} bytes ({total / 2**30:.2f} GiB)", flush=True)

    if args.download:
        for mid, revision in plans.items():
            try:
                huggingface_hub.snapshot_download(
                    repo_id=mid, cache_dir=cache, token=token, allow_patterns=ALLOW_PATTERNS,
                    revision=revision, dry_run=False,
                )
            except Exception:
                print(f"{mid}: download failed; check access and cache space/permissions.", file=sys.stderr)
                failed = True
                continue
            if _is_local(mid):
                print(f"{mid}: verified locally")
            else:
                print(f"{mid}: downloaded but not resolved locally; check snapshot completeness.",
                      file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())