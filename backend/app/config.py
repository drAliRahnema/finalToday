"""Application settings (environment driven, no hard-coded machine paths)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
try:  # pydantic-settings >=2
    from pydantic_settings import BaseSettings, SettingsConfigDict
except Exception:  # pragma: no cover - tiny fallback for minimal environments
    BaseSettings = object  # type: ignore
    SettingsConfigDict = dict  # type: ignore

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    if hasattr(BaseSettings, "model_config"):
        model_config = SettingsConfigDict(
            env_prefix="FINAL_TODAY_", env_file=str(BACKEND_DIR / ".env"), extra="ignore"
        )

    app_name: str = "Future-KL Lab"
    version: str = "2.0.0"
    hf_home: Path = Path("/mnt/cephfs/.cache/huggingface")
    description: str = "Clean-room Future-KL oracle (remove-only) + 25 KV-cache policies"
    data_dir: Path = BACKEND_DIR / "data"
    dataset_path: Path = BACKEND_DIR / "data" / "test_set.jsonl"
    findings_dir: Path = BACKEND_DIR / "data" / "findings"
    runs_dir: Path = BACKEND_DIR / "data" / "runs"
    frontend_dist: Path = PROJECT_DIR / "frontend" / "dist"
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173"
    )
    device: str = "auto"
    max_model_cache: int = 1
    max_prompt_tokens: int = 512
    min_prompt_tokens: int = 8
    max_m: int = 100
    min_frac: float = 0.05
    max_frac: float = 0.8
    max_sink: int = 8
    max_batch_units: int = 32
    max_jobs_keep: int = 300

    @property
    def cors_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if raw == "*":
            return ["*"]
        return [x.strip() for x in raw.split(",") if x.strip()]

    def ensure_dirs(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    # allow a JSON-friendly comma separated list if someone passes a plain dataclass
    if os.environ.get("FINAL_TODAY_CORS_ORIGINS"):
        s.cors_origins = os.environ["FINAL_TODAY_CORS_ORIGINS"]
    s.ensure_dirs()
    return s
