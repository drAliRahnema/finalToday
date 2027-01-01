"""GPT architecture variants from LLMs-from-scratch ch04.

Every variant keeps the same GPT base (learned absolute positions, LayerNorm,
GELU feed-forward, tied input/output embeddings) and changes exactly one
component, so Future-KL measurements stay comparable:

  mha         ch04/04_gqa/gpt_with_kv_mha.py             multi-head attention
  gqa         ch04/04_gqa/gpt_with_kv_gqa.py             grouped-query attention
  mla         ch04/05_mla/gpt_with_kv_mla.py             multi-head latent attention
  swa         ch04/06_swa/gpt_with_kv_swa.py             sliding-window attention
  moe         ch04/07_moe/gpt_with_kv_moe.py             mixture-of-experts feed-forward
  ffn         ch04/07_moe/gpt_with_kv_ffn.py             dense feed-forward baseline
  dsa         ch04/09_dsa/gpt_with_kv_dsa.py             DeepSeek sparse attention
  kv_sharing  ch04/10_kv-sharing/gpt_with_kv_sharing.py  cross-layer KV sharing

Reference: rasbt/LLMs-from-scratch, revision
656b1a9b5127056133a8730bd94537b0c52ce320 (Apache-2.0).

The reference keeps the cache inside every attention module.  Here the cache is
the shared ``KVCache`` object of the lab engine, so the same model can be scored
by ``app.engine.methods`` and ``app.engine.oracle`` without touching weights.

Public API (same contract as ``models_scratch.ScratchLM``)::

    out = model(input_ids, position_ids=None, cache=None, keep_last=None,
                block_keys=None, return_attn=False, return_qkv=False,
                return_cache=False, return_hidden=False, inputs_embeds=None)

    build_variant("gqa", cfg, seed=123)   # one variant
    build_family(cfg, seed=123)           # all eight, sharing the base GPT weights
"""
from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kv_cache import KVCache
from .models_scratch import LayerNorm, ScratchLM, causal_mask

# --------------------------------------------------------------------------- config

BASE_CONFIG: dict[str, Any] = {
    "vocab_size": 64,
    "context_length": 16,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}

VARIANT_NAMES: tuple[str, ...] = (
    "mha", "gqa", "mla", "swa", "moe", "ffn", "dsa", "kv_sharing",
)

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "mha": {
        "id": "mha",
        "name_fa": "توجه چندسری (MHA)",
        "name_en": "Multi-head attention",
        "source": "ch04/04_gqa/gpt_with_kv_mha.py",
        "defaults": {},
        "description_fa": "مدل پایه: هر سر توجه کلید و مقدار خودش را دارد.",
        "description_en": "Baseline: every query head owns its own key and value head.",
    },
    "gqa": {
        "id": "gqa",
        "name_fa": "توجه گروهی (GQA)",
        "name_en": "Grouped-query attention",
        "source": "ch04/04_gqa/gpt_with_kv_gqa.py",
        "defaults": {"n_kv_groups": 2},
        "description_fa": "چند سر پرسش یک گروه کلید و مقدار مشترک دارند؛ حافظهٔ KV به نسبت گروه‌ها کم می‌شود.",
        "description_en": "Several query heads share one key/value group; the KV cache shrinks by the group ratio.",
    },
    "mla": {
        "id": "mla",
        "name_fa": "توجه نهفتهٔ چندسری (MLA)",
        "name_en": "Multi-head latent attention",
        "source": "ch04/05_mla/gpt_with_kv_mla.py",
        "defaults": {"latent_dim": 8},
        "description_fa": "کلید و مقدار از یک بردار نهفتهٔ کوچک ساخته می‌شوند و فقط همان بردار در حافظه می‌ماند.",
        "description_en": "Keys and values are up-projected from a small latent vector; only the latent is cached.",
    },
    "swa": {
        "id": "swa",
        "name_fa": "توجه پنجرهٔ لغزان (SWA)",
        "name_en": "Sliding-window attention",
        "source": "ch04/06_swa/gpt_with_kv_swa.py",
        "defaults": {"sliding_window_size": 3},
        "description_fa": "هر پرسش فقط به چند توکن آخر نگاه می‌کند؛ ماسک پنجره از موقعیت مطلق ساخته می‌شود.",
        "description_en": "Each query sees only the last few tokens; the window mask is built from absolute positions.",
    },
    "moe": {
        "id": "moe",
        "name_fa": "ترکیب متخصصان (MoE)",
        "name_en": "Mixture-of-experts feed-forward",
        "source": "ch04/07_moe/gpt_with_kv_moe.py",
        "defaults": {"hidden_dim": 64, "num_experts": 4, "num_experts_per_tok": 2},
        "description_fa": "به‌جای یک شبکهٔ پیش‌رو، دو متخصص از میان چهار متخصص برای هر توکن انتخاب می‌شود.",
        "description_en": "Two of four experts are routed per token instead of one dense feed-forward.",
    },
    "ffn": {
        "id": "ffn",
        "name_fa": "شبکهٔ پیش‌رو متراکم (FFN)",
        "name_en": "Dense feed-forward",
        "source": "ch04/07_moe/gpt_with_kv_ffn.py",
        "defaults": {"hidden_dim": 64},
        "description_fa": "مرجع مقایسهٔ MoE: همان مدل پایه با یک شبکهٔ پیش‌روی متراکم.",
        "description_en": "MoE baseline: the same GPT with one dense feed-forward block.",
    },
    "dsa": {
        "id": "dsa",
        "name_fa": "توجه تُنُک دیپ‌سیک (DSA)",
        "name_en": "DeepSeek sparse attention",
        "source": "ch04/09_dsa/gpt_with_kv_dsa.py",
        "defaults": {"index_n_heads": 4, "index_head_dim": 8, "topk": 3},
        "description_fa": "یک شاخص‌گذار سبک برای هر پرسش فقط k توکن برتر را انتخاب می‌کند و بقیه پوشانده می‌شوند.",
        "description_en": "A lightweight indexer keeps the top-k tokens per query and masks the rest.",
    },
    "kv_sharing": {
        "id": "kv_sharing",
        "name_fa": "اشتراک KV میان لایه‌ها",
        "name_en": "Cross-layer KV sharing",
        "source": "ch04/10_kv-sharing/gpt_with_kv_sharing.py",
        "defaults": {"n_kv_producing_layers": 1},
        "description_fa": "فقط لایهٔ اول کلید و مقدار می‌سازد و لایه‌های بعدی همان‌ها را به کار می‌برند.",
        "description_en": "Only the first layer produces keys and values; later layers reuse them.",
    },
}


# --------------------------------------------------------------------------- helpers


def _capture(capture: Optional[dict], probs, q, k, v) -> None:
    if capture is None:
        return
    if "attn" in capture:
        capture["attn"].append(probs.detach())
    if "qkv" in capture:
        capture["qkv"].append((q.detach(), k.detach(), v.detach()))


def _attend(q, k, v, allowed, scale, dropout):
    """Scaled dot-product attention with a boolean ``allowed`` mask [B, 1, Tq, Tk]."""
    scores = (q @ k.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    probs = dropout(probs)
    return probs @ v, probs


def _append_extra(cache: KVCache, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
    """Append ``x`` to the per-layer side buffer (DSA keeps raw inputs for its indexer)."""
    extra = getattr(cache, "extra", None)
    if extra is None:
        extra = {}
        cache.extra = extra
    prev = extra.get(layer_idx)
    ctx = x if prev is None else torch.cat([prev, x], dim=1)
    extra[layer_idx] = ctx
    return ctx


def _block_masks(block_keys, n_layers: int, B: int, n_heads: int, n_kv_heads: int,
                 t_k: int) -> list[Optional[torch.Tensor]]:
    """Per-layer bool masks ``[B, n_heads, 1, t_k]`` (True = blocked key)."""
    if block_keys is None:
        return [None] * n_layers
    if isinstance(block_keys, torch.Tensor) and block_keys.dim() == 4:
        per_layer = [block_keys[i] for i in range(n_layers)]
    else:
        per_layer = [block_keys] * n_layers
    out: list[Optional[torch.Tensor]] = []
    for b in per_layer:
        if b is None:
            out.append(None)
            continue
        if b.dim() == 1:
            b = b[None, None, :]
        elif b.dim() == 2:
            b = b[:, None, :]
        elif b.dim() != 3:
            raise ValueError("bad block_keys rank")
        if b.shape[1] == 1:
            b = b.expand(-1, n_heads, -1)
        elif b.shape[1] == n_kv_heads and n_kv_heads != n_heads:
            b = b.repeat_interleave(n_heads // n_kv_heads, dim=1)
        elif b.shape[1] != n_heads:
            raise ValueError("block_keys head count does not match the model")
        out.append(b[:, :, None, :])
    return out


# --------------------------------------------------------------------------- attention


class MHAAttention(nn.Module):
    """ch04/04_gqa/gpt_with_kv_mha.py: plain multi-head attention."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.head_dim = d // self.n_heads
        self.d_out = d
        bias = bool(cfg.get("qkv_bias", False))
        self.W_query = nn.Linear(d, d, bias=bias)
        self.W_key = nn.Linear(d, d, bias=bias)
        self.W_value = nn.Linear(d, d, bias=bias)
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.get("drop_rate", 0.0))
        self.scale = self.head_dim ** -0.5

    def forward(self, x, allowed, cache, layer_idx, capture=None, shared_kv=None):
        B, T, _ = x.shape
        q = self.W_query(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.W_key(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = self.W_value(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if cache is not None:
            k, v = cache.append(layer_idx, k_new, v_new)
        else:
            k, v = k_new, v_new
        out, probs = _attend(q, k, v, allowed, self.scale, self.dropout)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_out))
        _capture(capture, probs, q, k, v)
        return out, k, v


class GQAAttention(nn.Module):
    """ch04/04_gqa/gpt_with_kv_gqa.py: grouped-query attention."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.n_kv_groups = int(cfg.get("n_kv_groups", max(1, self.n_heads // 2)))
        if self.n_heads % self.n_kv_groups:
            raise ValueError("n_heads must be divisible by n_kv_groups")
        self.group_size = self.n_heads // self.n_kv_groups
        self.head_dim = d // self.n_heads
        self.d_out = d
        bias = bool(cfg.get("qkv_bias", False))
        self.W_query = nn.Linear(d, d, bias=bias)
        self.W_key = nn.Linear(d, self.n_kv_groups * self.head_dim, bias=bias)
        self.W_value = nn.Linear(d, self.n_kv_groups * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.get("drop_rate", 0.0))
        self.scale = self.head_dim ** -0.5

    def forward(self, x, allowed, cache, layer_idx, capture=None, shared_kv=None):
        B, T, _ = x.shape
        q = self.W_query(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.W_key(x).view(B, T, self.n_kv_groups, self.head_dim).transpose(1, 2)
        v_new = self.W_value(x).view(B, T, self.n_kv_groups, self.head_dim).transpose(1, 2)
        if cache is not None:
            k, v = cache.append(layer_idx, k_new, v_new)
        else:
            k, v = k_new, v_new
        # repeat_interleave keeps the group order [K1, K1, K2, K2] (not [K1, K2, K1, K2]).
        kr = k.repeat_interleave(self.group_size, dim=1)
        vr = v.repeat_interleave(self.group_size, dim=1)
        out, probs = _attend(q, kr, vr, allowed, self.scale, self.dropout)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_out))
        _capture(capture, probs, q, kr, vr)
        return out, k, v


class MLAAttention(nn.Module):
    """ch04/05_mla/gpt_with_kv_mla.py: multi-head latent attention."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.head_dim = d // self.n_heads
        self.d_out = d
        self.latent_dim = int(cfg.get("latent_dim") or max(16, d // 8))
        bias = bool(cfg.get("qkv_bias", False))
        self.W_query = nn.Linear(d, d, bias=bias)
        self.W_DKV = nn.Linear(d, self.latent_dim, bias=bias)
        self.W_UK = nn.Linear(self.latent_dim, d, bias=bias)
        self.W_UV = nn.Linear(self.latent_dim, d, bias=bias)
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.get("drop_rate", 0.0))
        self.scale = self.head_dim ** -0.5

    def forward(self, x, allowed, cache, layer_idx, capture=None, shared_kv=None):
        B, T, _ = x.shape
        q = self.W_query(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        latent_new = self.W_DKV(x)  # [B, T, latent_dim]
        if cache is not None:
            # The latent is the only thing that lives in the cache: one "head" of
            # width latent_dim.  The engine buffer stores it in both slots.
            lat = latent_new.unsqueeze(1)  # [B, 1, T, latent_dim]
            lat_full, _ = cache.append(layer_idx, lat, lat)
            latent_total = lat_full[:, 0]  # [B, Tk, latent_dim]
        else:
            latent_total = latent_new
        Tk = latent_total.shape[1]
        k = self.W_UK(latent_total).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_UV(latent_total).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        out, probs = _attend(q, k, v, allowed, self.scale, self.dropout)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_out))
        _capture(capture, probs, q, k, v)
        return out, k, v


class SWAAttention(MHAAttention):
    """ch04/06_swa/gpt_with_kv_swa.py: the window mask is built by the model."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        self.sliding_window_size = int(cfg.get("sliding_window_size") or 3)


class LightningIndexer(nn.Module):
    """ch04/09_dsa/gpt_with_kv_dsa.py: gated sum of ReLU(q . k) index scores."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.W_q_index = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.W_k_index = nn.Linear(d_model, head_dim, bias=False)
        self.W_weights = nn.Linear(d_model, n_heads, bias=False)
        self.scale = head_dim ** -0.5

    def forward(self, x: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        """x [B, T, D], x_ctx [B, S, D] -> index scores [B, T, S]."""
        B, T, _ = x.shape
        q = self.W_q_index(x).view(B, T, self.n_heads, self.head_dim)
        k = self.W_k_index(x_ctx)  # [B, S, head_dim]
        raw = torch.relu(torch.einsum("bthd,bsd->bths", q, k) * self.scale)
        w = self.W_weights(x) * (self.n_heads ** -0.5)
        return torch.einsum("bth,bths->bts", w, raw)


class DSAAttention(nn.Module):
    """ch04/09_dsa/gpt_with_kv_dsa.py: dense attention with a top-k sparse mask."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.head_dim = d // self.n_heads
        self.d_out = d
        self.topk = int(cfg.get("topk", 3))
        bias = bool(cfg.get("qkv_bias", False))
        self.W_query = nn.Linear(d, d, bias=bias)
        self.W_key = nn.Linear(d, d, bias=bias)
        self.W_value = nn.Linear(d, d, bias=bias)
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.get("drop_rate", 0.0))
        self.scale = self.head_dim ** -0.5
        self.indexer = LightningIndexer(
            d, int(cfg.get("index_n_heads", 4)), int(cfg.get("index_head_dim", 8))
        )

    def forward(self, x, allowed, cache, layer_idx, capture=None, shared_kv=None):
        B, T, _ = x.shape
        q = self.W_query(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.W_key(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = self.W_value(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if cache is not None:
            k, v = cache.append(layer_idx, k_new, v_new)
            x_ctx = _append_extra(cache, layer_idx, x)
        else:
            k, v = k_new, v_new
            x_ctx = x
        Tk = k.shape[-2]

        scores = (q @ k.transpose(-1, -2)) * self.scale
        # The indexer never sees future or blocked positions.
        index_scores = self.indexer(x, x_ctx).masked_fill(~allowed[:, 0], float("-inf"))
        k_sel = min(self.topk, Tk)
        # ReLU makes exact ties common; a stable sort breaks them by position so
        # the selection is the same with and without the KV cache.
        order = torch.argsort(index_scores, dim=-1, descending=True, stable=True)
        top = order[..., :k_sel]  # [B, T, k]
        sparse = torch.full((B, T, Tk), float("-inf"), device=x.device, dtype=scores.dtype)
        sparse.scatter_(-1, top, 0.0)
        scores = (scores + sparse[:, None]).masked_fill(~allowed, float("-inf"))

        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        probs = self.dropout(probs)
        out = probs @ v
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_out))
        _capture(capture, probs, q, k, v)
        return out, k, v


class KVSharingAttention(nn.Module):
    """ch04/10_kv-sharing/gpt_with_kv_sharing.py: later layers reuse layer-0 K/V."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.head_dim = d // self.n_heads
        self.d_out = d
        bias = bool(cfg.get("qkv_bias", False))
        self.W_query = nn.Linear(d, d, bias=bias)
        self.W_key = nn.Linear(d, d, bias=bias)
        self.W_value = nn.Linear(d, d, bias=bias)
        self.out_proj = nn.Linear(d, d)
        self.dropout = nn.Dropout(cfg.get("drop_rate", 0.0))
        self.scale = self.head_dim ** -0.5

    def forward(self, x, allowed, cache, layer_idx, capture=None, shared_kv=None):
        B, T, _ = x.shape
        q = self.W_query(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if shared_kv is None:
            k_new = self.W_key(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v_new = self.W_value(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            if cache is not None:
                k, v = cache.append(layer_idx, k_new, v_new)
            else:
                k, v = k_new, v_new
        else:
            k, v = shared_kv
        out, probs = _attend(q, k, v, allowed, self.scale, self.dropout)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_out))
        _capture(capture, probs, q, k, v)
        return out, k, v


# --------------------------------------------------------------------------- feed-forward


class FeedForward(nn.Module):
    """ch04/07_moe/gpt_with_kv_ffn.py: dense GELU feed-forward."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["emb_dim"]
        hidden = int(cfg.get("hidden_dim") or 4 * d)
        self.layers = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, d),
        )

    def forward(self, x):
        return self.layers(x)


class MoEFeedForward(nn.Module):
    """ch04/07_moe/gpt_with_kv_moe.py: top-k routed SwiGLU experts."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["emb_dim"]
        hidden = int(cfg.get("hidden_dim") or 4 * d)
        self.emb_dim = d
        self.num_experts = int(cfg.get("num_experts", 4))
        self.num_experts_per_tok = int(cfg.get("num_experts_per_tok", 2))
        self.gate = nn.Linear(d, self.num_experts, bias=False)
        self.fc1 = nn.ModuleList([nn.Linear(d, hidden, bias=False) for _ in range(self.num_experts)])
        self.fc2 = nn.ModuleList([nn.Linear(d, hidden, bias=False) for _ in range(self.num_experts)])
        self.fc3 = nn.ModuleList([nn.Linear(hidden, d, bias=False) for _ in range(self.num_experts)])

    def forward(self, x):
        scores = self.gate(x)  # [B, T, E]
        topk_scores, topk_indices = torch.topk(scores, self.num_experts_per_tok, dim=-1)
        topk_probs = torch.softmax(topk_scores, dim=-1)

        batch, seq_len, _ = x.shape
        x_flat = x.reshape(batch * seq_len, -1)
        out_flat = torch.zeros(batch * seq_len, self.emb_dim, device=x.device, dtype=x.dtype)
        idx_flat = topk_indices.reshape(-1, self.num_experts_per_tok)
        prob_flat = topk_probs.reshape(-1, self.num_experts_per_tok)

        for expert_id in torch.unique(idx_flat).tolist():
            mask = idx_flat == expert_id
            token_mask = mask.any(dim=-1)
            selected = token_mask.nonzero(as_tuple=False).squeeze(-1)
            if selected.numel() == 0:
                continue
            expert_in = x_flat.index_select(0, selected)
            hidden = F.silu(self.fc1[expert_id](expert_in)) * self.fc2[expert_id](expert_in)
            expert_out = self.fc3[expert_id](hidden)
            slot = mask[selected].int().argmax(dim=-1, keepdim=True)
            weight = torch.gather(prob_flat.index_select(0, selected), -1, slot).squeeze(-1)
            out_flat.index_add_(0, selected, expert_out * weight.unsqueeze(-1))

        return out_flat.reshape(batch, seq_len, self.emb_dim)


# --------------------------------------------------------------------------- model


def _make_attention(variant: str, cfg: dict[str, Any]) -> nn.Module:
    return {
        "mha": MHAAttention,
        "gqa": GQAAttention,
        "mla": MLAAttention,
        "swa": SWAAttention,
        "moe": MHAAttention,
        "ffn": MHAAttention,
        "dsa": DSAAttention,
        "kv_sharing": KVSharingAttention,
    }[variant](cfg)


class GPTVariantBlock(nn.Module):
    def __init__(self, cfg: dict[str, Any], variant: str, layer_idx: int):
        super().__init__()
        self.ln_1 = LayerNorm(cfg["emb_dim"], eps=1e-5)
        self.attn = _make_attention(variant, cfg)
        self.ln_2 = LayerNorm(cfg["emb_dim"], eps=1e-5)
        self.mlp = MoEFeedForward(cfg) if variant == "moe" else FeedForward(cfg)

    def forward(self, x, allowed, cache, layer_idx, capture=None, shared_kv=None):
        out, k, v = self.attn(self.ln_1(x), allowed, cache, layer_idx, capture, shared_kv)
        x = x + out
        x = x + self.mlp(self.ln_2(x))
        return x, (k, v)


class GPTVariantModel(ScratchLM):
    """One GPT base, one changed component (see ``VARIANT_SPECS``)."""

    kind = "gpt_variant"

    def __init__(self, cfg: dict[str, Any], variant: str = "mha",
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        if variant not in VARIANT_SPECS:
            raise ValueError(f"unknown GPT variant: {variant!r}")
        self.variant = variant
        self.cfg = dict(cfg)
        self.dtype = dtype
        self.d = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.head_dim = self.d // self.n_heads
        self.n_layers = cfg["n_layers"]
        self.vocab_size = cfg["vocab_size"]
        self.context_length = cfg["context_length"]
        self.tied_lm_head = True
        self.sliding_window_size = (
            int(cfg.get("sliding_window_size") or 3) if variant == "swa" else None
        )
        self.n_kv_producing_layers = (
            int(cfg.get("n_kv_producing_layers", 1)) if variant == "kv_sharing" else self.n_layers
        )
        if not 1 <= self.n_kv_producing_layers <= self.n_layers:
            raise ValueError("n_kv_producing_layers must be between 1 and n_layers")
        self.n_kv_heads = self._kv_heads(cfg)

        self.wte = nn.Embedding(self.vocab_size, self.d)
        self.wpe = nn.Embedding(self.context_length, self.d)
        self.h = nn.ModuleList(
            [GPTVariantBlock(cfg, variant, i) for i in range(self.n_layers)]
        )
        self.ln_f = LayerNorm(self.d, eps=1e-5)
        self.final_norm = self.ln_f
        self.to(dtype)

    def _kv_heads(self, cfg: dict[str, Any]) -> int:
        if self.variant == "gqa":
            return int(cfg.get("n_kv_groups", max(1, self.n_heads // 2)))
        if self.variant == "mla":
            return 1  # the cached object is the latent vector
        return self.n_heads

    # -- shared GPT base -----------------------------------------------------
    def _embed(self, ids):
        return self.wte(ids)

    def _lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.wte.weight)

    def _window_mask(self, position_ids, cache, t_k, device):
        B, T = position_ids.shape
        pos = getattr(cache, "pos", None) if cache is not None else None
        if pos is not None and pos.shape[0] == B:
            k_pos = torch.cat([pos.to(device), position_ids], dim=1)
        elif t_k == T:
            # No cached prefix: the keys are exactly the current tokens, so their
            # positions are the (possibly gapped) position_ids themselves.
            k_pos = position_ids
        else:
            k_pos = torch.arange(t_k, device=device)[None].expand(B, -1)
        diff = position_ids[:, :, None] - k_pos[:, None, :]
        return (diff < self.sliding_window_size)[:, None]

    def _run_blocks(self, x, position_ids, cache, block_keys, capture, use_cache):
        B, T, _ = x.shape
        x = x + self.wpe(position_ids)
        t_cache = cache.length if cache is not None else 0
        t_k = t_cache + T
        allowed = causal_mask(T, t_k, x.device)[None, None]
        if self.sliding_window_size is not None:
            allowed = allowed & self._window_mask(position_ids, cache, t_k, x.device)
        block_list = _block_masks(block_keys, self.n_layers, B, self.n_heads,
                                  self.n_kv_heads, t_k)
        c = cache if cache is not None else (KVCache(self.n_layers) if use_cache else None)

        shared = None
        for i, blk in enumerate(self.h):
            bl = block_list[i]
            allowed_i = allowed if bl is None else allowed & (~bl)
            kv_in = shared if (self.variant == "kv_sharing"
                               and i >= self.n_kv_producing_layers) else None
            x, produced = blk(x, allowed_i, c, i, capture, shared_kv=kv_in)
            if self.variant == "kv_sharing" and i < self.n_kv_producing_layers:
                shared = produced

        if c is not None:
            c.length = t_k
            c.pos = position_ids if c.pos is None else torch.cat((c.pos, position_ids), dim=1)
        return x


# --------------------------------------------------------------------------- factory


def build_variant(variant: str, cfg: Optional[dict[str, Any]] = None,
                  seed: int = 123, dtype: torch.dtype = torch.float32) -> GPTVariantModel:
    """Build one variant with deterministic weights."""
    merged = {**BASE_CONFIG, **VARIANT_SPECS[variant]["defaults"], **(cfg or {})}
    torch.manual_seed(seed)
    model = GPTVariantModel(merged, variant=variant, dtype=dtype)
    model.eval()
    return model


def share_weights(src: nn.Module, dst: nn.Module) -> list[str]:
    """Copy every parameter whose name and shape match; return the copied names."""
    src_sd = src.state_dict()
    copied: list[str] = []
    with torch.no_grad():
        for name, param in dst.state_dict().items():
            other = src_sd.get(name)
            if other is not None and other.shape == param.shape:
                param.copy_(other)
                copied.append(name)
    return copied


def build_family(cfg: Optional[dict[str, Any]] = None, seed: int = 123,
                 dtype: torch.dtype = torch.float32) -> dict[str, GPTVariantModel]:
    """All eight variants on one shared GPT base (same seed -> same base weights)."""
    base = build_variant("mha", cfg, seed=seed, dtype=dtype)
    family = {"mha": base}
    for name in VARIANT_NAMES:
        if name == "mha":
            continue
        model = build_variant(name, cfg, seed=seed, dtype=dtype)
        share_weights(base, model)
        family[name] = model
    return family


def kv_cache_bytes(model: GPTVariantModel, tokens: int, dtype_bytes: int = 4) -> int:
    """Logical KV-cache size for ``tokens`` positions (what the variant really stores)."""
    if model.variant == "mla":
        per_layer = model.cfg.get("latent_dim") or max(16, model.d // 8)
        return int(tokens * model.n_layers * per_layer * dtype_bytes)
    if model.variant == "kv_sharing":
        layers = model.n_kv_producing_layers
    else:
        layers = model.n_layers
    return int(tokens * layers * model.n_kv_heads * model.head_dim * 2 * dtype_bytes)


# --------------------------------------------------------------------------- demo


def _main() -> None:  # pragma: no cover - manual check
    import json

    family = build_family()
    ids = torch.tensor([[1, 7, 3, 11, 5]])
    rows = []
    for name, model in family.items():
        with torch.no_grad():
            logits = model(ids)["logits"]
        rows.append({
            "variant": name,
            "params": sum(p.numel() for p in model.parameters()),
            "kv_bytes_per_token": kv_cache_bytes(model, 1),
            "logits_shape": list(logits.shape),
            "finite": bool(torch.isfinite(logits).all()),
        })
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":  # pragma: no cover
    _main()
