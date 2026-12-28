"""Core abstractions for the kv_bench v2 harness.

This module is imported as ``kv_bench.methods.base`` (per the architecture
in the reference design). It defines:

* :class:`LayerContext`  -- the per-layer view of a sample that every
  eviction method and the oracle consume.
* :class:`SelectionResult` -- what a method returns.
* :class:`EvictionMethod`  -- the abstract base every method implements.
* A registry (``register``/``get_method``/``available_methods``/``unregister``).

HETA is deliberately NOT registered here as an eviction method -- it plays
the *oracle* role only (see ``kv_bench.oracle``).
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

_REGISTRY: Dict[str, "type[EvictionMethod]"] = {}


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
        idx = np.argpartition(-scores, k - 1)[:k]
        mask[idx] = True
        return mask

    @staticmethod
    def _sink_and_recent_mask(seq_len: int, sink: int, recent: int) -> np.ndarray:
        mask = np.zeros(seq_len, dtype=bool)
        mask[: min(sink, seq_len)] = True
        if recent > 0:
            mask[max(0, seq_len - recent):] = True
        return mask

    def __repr__(self) -> str:
        return f"<EvictionMethod {self.method_name}>"
