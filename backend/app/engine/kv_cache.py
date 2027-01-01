"""Optimized KV cache.

Follows the design of
``rasbt/LLMs-from-scratch/ch04/03_kv-cache/gpt_with_kv_cache_optimized.py``:

* one pre-allocated tensor pair ``cache_k`` / ``cache_v`` per decoder layer,
  shaped ``[batch, n_kv_heads, capacity, head_dim]``;
* a single write pointer ``ptr_cur`` (``length``) shared by all layers;
* sliding-window overflow handled by shifting the buffer left (cheap
  view-copy, exactly the reference behaviour);
* ``reset()`` / ``reset_kv_cache()`` drop all cached state.

The reference keeps the buffers inside every attention module; here the cache
is one explicit object passed to ``forward(..., cache=...)``.  This is the only
change needed to use the same layout across Qwen3, Gemma3 and GPT-2 and to
support keep/mask based KV policies without touching model weights.

Positions are stored in ``pos`` (optional, ``[B, length]``) so model code can
build sliding-window masks from absolute positions, as in Gemma3.
"""
from __future__ import annotations

import torch


def _next_capacity(required: int, minimum: int = 64) -> int:
    cap = max(required, minimum)
    # grow geometrically to amortise re-allocations
    p = 1
    while p < cap:
        p *= 2
    return p


class KVCache:
    def __init__(self, n_layers: int = 0, window_size: int | None = None):
        self.n_layers = int(n_layers)
        self.window_size = int(window_size) if window_size else None
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self):
        self.hybrid_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # Per-layer side buffers that are not K/V (DSA keeps the raw attention
        # input there for its lightning indexer).  Keyed by layer index.
        self.extra: dict[int, torch.Tensor] = {}
        self._capacity = 0
        self.cache_k: list[torch.Tensor | None] = [None] * self.n_layers
        self.cache_v: list[torch.Tensor | None] = [None] * self.n_layers
        self.ptr_cur = 0
        self.pos = None

    reset_kv_cache = reset

    @property
    def length(self) -> int:
        return self.ptr_cur

    @length.setter
    def length(self, value: int):
        self.ptr_cur = int(value)

    # ------------------------------------------------------------------ internals
    def _grow(self, capacity: int, ref_k: torch.Tensor):
        """Re-allocate every layer buffer to ``capacity`` slots, preserving data."""
        for l in range(self.n_layers):
            k = self.cache_k[l]
            v = self.cache_v[l]
            if k is None:
                self.cache_k[l] = torch.zeros(
                    ref_k.shape[0], ref_k.shape[1], capacity, ref_k.shape[3],
                    device=ref_k.device, dtype=ref_k.dtype)
                self.cache_v[l] = torch.zeros_like(self.cache_k[l])
            else:
                nk = torch.zeros(k.shape[0], k.shape[1], capacity, k.shape[3],
                                 device=k.device, dtype=k.dtype)
                nv = torch.zeros_like(nk)
                n = min(self.ptr_cur, k.shape[2])
                if n > 0:
                    nk[:, :, :n] = k[:, :, :n]
                    nv[:, :, :n] = v[:, :, :n]
                self.cache_k[l], self.cache_v[l] = nk, nv
        if self.cache_k[0] is not None:
            self._capacity = self.cache_k[0].shape[2]

    def _shift_overflow(self, overflow: int):
        """Drop the oldest ``overflow`` slots (reference window shift)."""
        n = self.ptr_cur
        keep = n - overflow
        for l in range(self.n_layers):
            k = self.cache_k[l]
            v = self.cache_v[l]
            if k is None:
                continue
            if keep > 0:
                k[:, :, :keep] = k[:, :, overflow:n].clone()
                v[:, :, :keep] = v[:, :, overflow:n].clone()
        self.ptr_cur = keep
        if self.pos is not None:
            self.pos = self.pos[:, overflow:].clone() if self.pos.shape[1] > overflow else None
        for layer, buf in list(self.extra.items()):
            if buf is not None and buf.dim() >= 2 and buf.shape[1] == n:
                self.extra[layer] = buf[:, overflow:].clone()

    def _ensure(self, layer_idx: int, k_new: torch.Tensor):
        B, H, T, D = k_new.shape
        if self.window_size is not None and T > self.window_size:
            raise ValueError("a single write cannot exceed the cache window")
        old = self.cache_k[layer_idx]
        if old is not None and (old.shape[:2] != (B, H) or old.size(3) != D
                                or old.dtype != k_new.dtype or old.device != k_new.device):
            raise ValueError("cache geometry changed; reset the cache before reuse")
        required = self.ptr_cur + T
        if self.window_size is not None and required > self.window_size:
            self._shift_overflow(required - self.window_size)
            required = self.ptr_cur + T
            cap = self.window_size
        else:
            cap = self._capacity if getattr(self, "_capacity", 0) else 0
            if self.window_size is not None:
                cap = max(cap, self.window_size)
        if self.cache_k[layer_idx] is None or self.cache_k[layer_idx].shape[2] < required:
            self._grow(self.window_size or _next_capacity(required), k_new)

    # ------------------------------------------------------------------ write
    def append(self, layer_idx: int, keys_new: torch.Tensor, values_new: torch.Tensor):
        """Write new K/V chunk at ``ptr_cur`` and return the full visible cache.

        Returns ``(keys, values)`` views of shape ``[B, H, ptr_cur + T, D]``.
        The caller (model) advances ``cache.length`` once after all layers ran,
        so every layer writes at the same offset, like the reference file where
        all attention modules share the same write pointer value.
        """
        self._ensure(layer_idx, keys_new)
        start = self.ptr_cur
        end = start + keys_new.shape[2]
        self.cache_k[layer_idx][:, :, start:end] = keys_new.detach()
        self.cache_v[layer_idx][:, :, start:end] = values_new.detach()
        return self.cache_k[layer_idx][:, :, :end], self.cache_v[layer_idx][:, :, :end]

    # ------------------------------------------------------------------ read / evict helpers
    def get(self, layer_idx: int):
        if self.cache_k[layer_idx] is None:
            return None, None
        return (self.cache_k[layer_idx][:, :, : self.ptr_cur],
                self.cache_v[layer_idx][:, :, : self.ptr_cur])

    def keep_columns(self, keep: torch.Tensor):
        """Compact every layer to the columns selected by ``keep`` (bool/indices).

        ``keep`` is applied on the shared axis ``[0..ptr_cur)``.  Used by KV
        policies that actually evict cache slots; the column positions stay
        controlled by the model's ``position_ids`` (no re-indexing).  As in the
        ``myTest`` KV-cache utility, duplicate and out-of-range integer indices
        are removed and the surviving indices are applied in ascending causal
        order; a bool mask must match the current cache length exactly.
        """
        if not isinstance(keep, torch.Tensor):
            keep = torch.as_tensor(keep)
        if keep.dim() != 1:
            raise ValueError("keep must be one-dimensional")
        if keep.dtype == torch.bool:
            if keep.numel() != self.ptr_cur:
                raise ValueError("bool keep mask must match the cache length")
            keep = keep.nonzero(as_tuple=False).flatten()
        elif keep.dtype.is_floating_point or keep.dtype.is_complex:
            raise ValueError("keep indices must be integers or a bool mask")
        else:
            keep = keep.to(torch.long)
            if keep.numel():
                keep = keep[(keep >= 0) & (keep < self.ptr_cur)]
        keep = torch.unique(keep, sorted=True)
        for l in range(self.n_layers):
            if self.cache_k[l] is None:
                continue
            self.cache_k[l][:, :, : keep.numel()] = self.cache_k[l][:, :, keep].clone()
            self.cache_v[l][:, :, : keep.numel()] = self.cache_v[l][:, :, keep].clone()
        if self.pos is not None:
            self.pos = self.pos[:, keep].clone()
        for layer, buf in list(self.extra.items()):
            if buf is not None and buf.dim() >= 2 and buf.shape[1] == self.ptr_cur:
                self.extra[layer] = buf[:, keep].clone()
        self.ptr_cur = int(keep.numel())
