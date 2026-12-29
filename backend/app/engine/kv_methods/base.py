"""Layer-level KV policy adapters. See docs/policies.md for proxy limitations."""
from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from functools import wraps
from time import perf_counter
from typing import Callable, Dict, Optional

import numpy as np

_REGISTRY: Dict[str, "type[EvictionMethod]"] = {}
_LOG = logging.getLogger(__name__)


def register(name: str) -> Callable[[type], type]:
    """Class decorator: register an EvictionMethod under a unique id."""

    def _wrap(cls: type) -> type:
        if name in _REGISTRY:
            raise ValueError(
                f"Eviction method '{name}' already registered "
                f"(by {_REGISTRY[name].__name__})."
            )
        _REGISTRY[name] = cls
        cls.method_name = name
        select = cls.select_keep_mask

        @wraps(select)
        def traced(self: EvictionMethod, ctx: LayerContext) -> SelectionResult:
            """Use application log handlers; do not dump prompt tensors or create files."""
            if not _LOG.isEnabledFor(logging.DEBUG):
                return select(self, ctx)
            started = perf_counter()
            try:
                result: SelectionResult = select(self, ctx)
            except Exception:
                _LOG.exception("KV policy=%s layer=%d N=%d B=%d", name, ctx.layer_idx, ctx.seq_len, ctx.budget)
                raise
            _LOG.debug(
                "KV policy=%s layer=%d H=%d D=%d capacity=min(%d,max(0,%d))=%d "
                "sink=%d window=%d kept=%s info=%s elapsed_ms=%.3f",
                name, ctx.layer_idx, ctx.num_heads, ctx.head_dim, ctx.seq_len, ctx.budget,
                ctx.capacity, ctx.sink_tokens, ctx.observation_window,
                np.flatnonzero(result.keep_mask).tolist(), result.info, (perf_counter() - started) * 1000,
            )
            return result

        cls.select_keep_mask = traced
        return cls

    return _wrap


def get_method(name: str) -> "EvictionMethod":
    if name not in _REGISTRY:
        raise KeyError(f"Unknown eviction method '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def available_methods() -> list[str]:
    return sorted(_REGISTRY)


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


@dataclass
class LayerContext:
    """Everything a method/oracle is allowed to look at for one layer."""

    seq_len: int
    num_heads: int
    head_dim: int
    keys: np.ndarray            # (num_heads, seq_len, head_dim) float32
    queries: np.ndarray         # (num_heads, seq_len, head_dim) float32
    attn: np.ndarray            # (num_heads, seq_len, seq_len) float32, causal
    budget: int                 # how many KV positions the method may keep
    sink_tokens: int = 4
    observation_window: int = 32
    layer_idx: int = 0
    #: total number of layers in the stack (>=1). Layer-wise budget methods
    #: (PyramidKV) use this to shape their per-layer allocation; it is 0 only
    #: for a hand-built context that never runs such a method.
    num_layers: int = 1
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    #: optional extra data, e.g. {"text": str, "sample_id": str} for oracles
    #: that need the raw text (real HETA attribution).
    aux: dict = field(default_factory=dict)

    @property
    def capacity(self) -> int:
        """Physical token limit; head-specific allocations may differ."""
        return min(self.seq_len, max(0, int(self.budget)))

    def protected(self, recent: int = 0, *, sink: int | None = None) -> np.ndarray:
        """Reserve the prefix first and the newest affordable suffix second."""
        prefix = min(self.capacity, max(0, self.sink_tokens if sink is None else sink))
        tail = min(self.capacity - prefix, max(0, recent))
        return EvictionMethod._sink_and_recent_mask(self.seq_len, prefix, tail)


@dataclass
class SelectionResult:
    """Output of an eviction method."""

    keep_mask: np.ndarray                          # bool (seq_len,)
    per_head_keep_mask: Optional[np.ndarray] = None  # bool (num_heads, seq_len)
    scores: Optional[np.ndarray] = None            # float (seq_len,) importance used
    info: dict = field(default_factory=dict)


class EvictionMethod(abc.ABC):
    """Base for every KV eviction/compression strategy."""

    method_name: str = "base"
    description: str = ""
    source: str = ""

    @abc.abstractmethod
    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        """Return which of ctx.seq_len positions to keep, within ctx.budget."""
        raise NotImplementedError

    @staticmethod
    def _topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
        k = int(min(max(k, 0), scores.shape[-1]))
        mask = np.zeros_like(scores, dtype=bool)
        if k <= 0:
            return mask
        if k == scores.size:
            mask.fill(True)
            return mask
        # Partition is linear but arbitrary on ties. Resolve the cutoff by index.
        cutoff = np.partition(scores, scores.size - k)[-k]
        mask = scores > cutoff
        ties = np.flatnonzero(scores == cutoff)
        mask[ties[:k - int(mask.sum())]] = True
        return mask

    @staticmethod
    def _project_heads(
        ctx: LayerContext, per_head: np.ndarray, scores: np.ndarray, protected: np.ndarray,
    ) -> np.ndarray:
        """Prefer protected positions, then the union, then fill by score."""
        order = np.lexsort((np.arange(ctx.seq_len), -scores, ~per_head.any(axis=0), ~protected))
        keep = np.zeros(ctx.seq_len, dtype=bool)
        keep[order[:ctx.capacity]] = True
        return keep

    @staticmethod
    def _sink_and_recent_mask(seq_len: int, sink: int, recent: int) -> np.ndarray:
        mask = np.zeros(seq_len, dtype=bool)
        mask[: min(sink, seq_len)] = True
        if recent > 0:
            mask[max(0, seq_len - recent):] = True
        return mask

    def __repr__(self) -> str:
        return f"<EvictionMethod {self.method_name}>"
