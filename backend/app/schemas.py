"""Pydantic request/response contracts for the Future-KL Lab API."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from . import registry
from .config import get_settings


class RunRequest(BaseModel):
    task: Literal["oracle", "methods"] = "oracle"
    model_id: str = registry.DEFAULT_MODEL_ID
    dataset_idx: Optional[int] = None
    text: Optional[str] = Field(default=None, max_length=24_000)
    m: int = Field(default=100, ge=1, le=100)
    frac: float = Field(default=0.2, ge=0.05, le=0.8)
    sink: int = Field(default=4, ge=0, le=8)
    max_tokens: int = Field(default=384, ge=32, le=512)
    batch_units: int = Field(default=16, ge=1, le=32)
    observation_window: int = Field(default=32, ge=4, le=128)
    apply_chat_template: bool = True

    @field_validator("model_id")
    @classmethod
    def _known_model(cls, v: str) -> str:
        if v not in registry.MODEL_SPECS:
            raise ValueError(f"model_id must be one of {sorted(registry.MODEL_SPECS)}")
        return v

    @model_validator(mode="after")
    def _check_input_and_limits(self) -> "RunRequest":
        if (self.dataset_idx is None) == (self.text is None or not self.text.strip()):
            raise ValueError("provide exactly one of dataset_idx or text")
        s = get_settings()
        if self.m > s.max_m:
            raise ValueError(f"m must be <= {s.max_m}")
        if self.max_tokens > s.max_prompt_tokens:
            raise ValueError(f"max_tokens must be <= {s.max_prompt_tokens}")
        if self.sink > s.max_sink:
            raise ValueError(f"sink must be <= {s.max_sink}")
        if self.batch_units > s.max_batch_units:
            raise ValueError(f"batch_units must be <= {s.max_batch_units}")
        return self


class JobSummary(BaseModel):
    id: str
    task: str
    status: str
    progress: float
    stage: str
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    model_id: Optional[str] = None
    prompt_preview: Optional[str] = None
    prompt_kind: Optional[str] = None
    config: dict[str, Any] = Field(default_factory=dict)
    runtime_s: Optional[float] = None
    result_available: bool = False


class JobDetail(JobSummary):
    result: Optional[dict[str, Any]] = None


class RunCreated(BaseModel):
    id: str
    status: str
    reused: bool = False
    poll_url: str
    events_url: str


class MethodInfo(BaseModel):
    name: str
    label_fa: str
    group: str
    group_label_fa: str
    group_label_en: str
    group_color: str
    source: str
    description: str


class ModelInfo(BaseModel):
    id: str
    name: str
    family: str
    family_label_en: str
    family_label_fa: str
    params: str
    params_num: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    global_head_dim: int | None = None
    num_kv_shared_layers: int = 0
    vocab_size: int
    context_length: int
    rope_base: float
    rope_local_base: Optional[float]
    sliding_window: Optional[int]
    query_pre_attn_scalar: Optional[int]
    tie_embeddings: bool
    norm: str
    activation: str
    layer_types: list[str]
    description_en: str
    description_fa: str
    kv_ratio: float
    group_size: int
    cached: bool
    loaded: bool


class DatasetItemSummary(BaseModel):
    id: int
    idx: int
    category: str
    language: str
    prompt_chars: int
    preview: str
    gold_preview: str = ""


class DatasetItem(DatasetItemSummary):
    prompt: str
    gold: Optional[str] = None


class DatasetListResponse(BaseModel):
    items: list[DatasetItemSummary]
    categories: list[dict[str, Any]]
    count: int
    source: str


class ConfigResponse(BaseModel):
    app_name: str
    version: str
    protocol: dict[str, Any]
    limits: dict[str, Any]
    device: str
    models: list[str]
    tasks: list[str]
