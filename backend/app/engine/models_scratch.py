"""From-scratch transformer models used for the clean-room Future-KL study.

Every model here is a small, auditable PyTorch implementation adapted from the
`rasbt/LLMs-from-scratch` (ch04/ch05) and `rasbt/reasoning-from-scratch` (chC/chD)
reference code:

  * GPT2Model   -- GPT-2 style decoder (learned absolute positions, LayerNorm, GELU)
                   from LLMs-from-scratch ch04 (03_kv-cache / 04_gqa style).
  * Qwen3Model  -- RMSNorm + RoPE + GQA + QK-norm + SwiGLU from chC / ch05/11_qwen3.
  * Gemma3Model -- RMSNorm (1+w) + RoPE (local/global) + sliding-window pattern +
                   GeGLU + query scaling from ch05/12_gemma3.

The public API is uniform:

    out = model(input_ids, position_ids=None, cache=None, keep_last=None,
                block_keys=None, return_attn=False, return_qkv=False,
                use_cache=False)

  * `position_ids`  LongTensor [B, T] (RoPE index or absolute position index).
  * `cache`         KVCache of past K/V; when given, `input_ids` are new tokens only.
  * `keep_last`     int k: only project the last k hidden states through lm_head.
  * `block_keys`    optional bool tensor (`[B, T_total]` or `[L, B, H_kv, T_total]`)
                    marking KEY positions to mask out (True = blocked). Prompt
                    positions only; continuation positions are never blocked.
                    Works in full forward (cache=None); this is the faithful
                    per-layer/per-head eviction evaluation path.
  * `return_attn`   also return per-layer attention probabilities [B, H, T_q, T_k].
  * `return_qkv`    also return per-layer post-RoPE Q, K, V.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kv_cache import KVCache  # optimized pre-allocated cache (rasbt ch04/03_kv-cache style)

# ----------------------------------------------------------------------------- utils


def rope_inv_freq(head_dim: int, base: float, device=None) -> torch.Tensor:
    return 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))


def rope_cos_sin(inv_freq: torch.Tensor, positions: torch.Tensor):
    """positions [B, T] -> cos, sin [B, T, head_dim] (float32)."""
    ang = positions.float()[..., None] * inv_freq[None, None, :]
    emb = torch.cat([ang, ang], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, T, D]; cos/sin [B, T, D] -> rotated x in x.dtype."""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    rot = torch.cat((-x2, x1), dim=-1)
    c = cos.to(x.dtype)[:, None, :, :]
    s = sin.to(x.dtype)[:, None, :, :]
    return x * c + rot * s


class RMSNorm(nn.Module):
    """HF-compatible RMSNorm variants.

    mode='qwen3': normalise in fp32, cast back, multiply by weight (in input dtype).
    mode='gemma': normalise in fp32, multiply by (1 + weight) in fp32, cast back.
    """

    def __init__(self, dim: int, eps: float = 1e-6, mode: str = "qwen3"):
        super().__init__()
        self.eps = eps
        self.mode = mode
        self.weight = nn.Parameter(torch.ones(dim) if mode == "qwen3" else torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        xn = xf * torch.rsqrt(var + self.eps)
        if self.mode == "qwen3":
            return self.weight * xn.to(input_dtype)
        out = xn * (1.0 + self.weight.float())
        return out.type_as(x)


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


# ----------------------------------------------------------------------------- masks


def causal_mask(t_q: int, t_k: int, device=None) -> torch.Tensor:
    """[T_q, T_k] bool, True = attend (j <= i for aligned endings).

    Full forward (t_q == t_k): standard lower-triangular.
    With cache: new queries are the LAST t_q positions of the total sequence, so
    query i (0-based among new) corresponds to absolute index t_k - t_q + i and may
    attend to every key j <= t_k - t_q + i.
    """
    if t_q == t_k:
        return torch.tril(torch.ones(t_q, t_k, dtype=torch.bool, device=device))
    q_idx = torch.arange(t_q, device=device)[:, None] + (t_k - t_q)
    k_idx = torch.arange(t_k, device=device)[None, :]
    return k_idx <= q_idx


def _apply_key_block(allowed: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
    """allowed [B, 1 or H, Tq, Tk] bool; block [B, 1 or H, Tk] bool -> AND."""
    return allowed & (~block[:, :, None, :])


# ----------------------------------------------------------------------------- base LM
class ScratchLM(nn.Module):
    kind = "base"

    #: filled by subclasses
    n_layers: int = 0
    n_kv_heads: int = 0
    n_heads: int = 0
    head_dim: int = 0
    vocab_size: int = 0
    tied_lm_head: bool = False

    def __init__(self):
        super().__init__()
        self._qkv_out = None
        self._attn_out = None
        self._logits_out = None
        self._hidden_out = None

    # -- to be overridden: one decoder block takes hidden + a callable attention
    def _run_blocks(self, x, position_ids, cache, block_keys, capture, use_cache):
        raise NotImplementedError

    def _lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.out_head(hidden)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[KVCache] = None,
        keep_last: Optional[int] = None,
        block_keys: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        return_qkv: bool = False,
        return_cache: bool = False,
        return_hidden: bool = False,
        inputs_embeds: Optional[torch.Tensor] = None,
    ):
        if input_ids is None and inputs_embeds is None:
            raise ValueError("need input_ids or inputs_embeds")
        if inputs_embeds is None:
            x = self._embed(input_ids)
            T = input_ids.shape[1]
            B = input_ids.shape[0]
        else:
            x = inputs_embeds
            T = x.shape[1]
            B = x.shape[0]
        if cache is None and return_cache:
            cache = KVCache(self.n_layers)
        if position_ids is None:
            offset = cache.length if cache is not None else 0
            position_ids = torch.arange(offset, offset + T, device=x.device)[None].expand(B, T)
            if cache is not None and offset and cache.pos is not None:
                position_ids = cache.pos[:, -1:] + torch.arange(1, T + 1, device=x.device)
        if cache is not None and cache.window_size and cache.length + T > cache.window_size:
            if T > cache.window_size:
                raise ValueError("input chunk exceeds cache window")
            cache._shift_overflow(cache.length + T - cache.window_size)
        if position_ids.shape[1] != T:
            raise ValueError("position_ids length mismatch")

        capture = {}
        if return_attn:
            capture["attn"] = []
        if return_qkv:
            capture["qkv"] = []
        x = self._run_blocks(x, position_ids, cache, block_keys, capture, return_cache or cache is not None)
        x = self.final_norm(x)
        if return_hidden:
            capture["hidden"] = x
        if keep_last is not None and keep_last < T:
            hidden = x[:, -keep_last:]
        else:
            hidden = x
        logits = self._lm_head(hidden)

        res = {"logits": logits}
        if cache is not None:
            res["cache"] = cache
        if return_attn:
            res["attn"] = capture["attn"]
        if return_qkv:
            res["qkv"] = capture["qkv"]
        if return_hidden:
            res["hidden"] = capture["hidden"]
        return res

    # -- greedy generation using the optimized cache (rasbt generate_text_simple_cached)
    @torch.no_grad()
    def greedy_generate(self, ids: torch.Tensor, max_new_tokens: int, eos_token_ids: Optional[set] = None):
        from .generation import generate_text_simple_cached
        if ids.shape[0] != 1:
            raise ValueError("greedy_generate supports B=1")
        out = generate_text_simple_cached(self, ids, max_new_tokens,
                                          eos_token_ids=eos_token_ids, temperature=0.0)
        return out[:, ids.shape[1]:]


# ----------------------------------------------------------------------------- GPT2
class GPT2Attention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.d = d
        self.c_attn = nn.Linear(d, 3 * d, bias=True)
        self.c_proj = nn.Linear(d, d, bias=True)
        self.register_buffer("bias", torch.tril(torch.ones(1024, 1024)), persistent=False)

    def forward(self, x, allowed, block, cache, layer_idx, capture=None, collect_qkv=False, mode=None):
        """x [B, T, D]; allowed [B,1,Tq,Tk]; block [B,1,Tk] or None; cache in-out list."""
        B, T, D = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if cache is not None:
            k, v = cache.append(layer_idx, k, v)
        scores = (q @ k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(~allowed, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = probs @ v
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.c_proj(out)
        if capture is not None:
            if "attn" in capture:
                capture["attn"].append(probs.detach())
            if "qkv" in capture:
                capture["qkv"].append((q.detach(), k.detach(), v.detach()))
        return out, k, v


class GPT2Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln_1 = LayerNorm(d, eps=1e-5)
        self.attn = GPT2Attention(d, n_heads)
        self.ln_2 = LayerNorm(d, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * d, d, bias=True),
        )

    def forward(self, x, allowed, block, cache, layer_idx, capture=None, collect_qkv=False):
        x = x + self.attn(self.ln_1(x), allowed, block, cache, layer_idx, capture, collect_qkv)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2Model(ScratchLM):
    kind = "gpt2"

    def __init__(self, cfg: dict, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = dict(cfg)
        self.dtype = dtype
        self.d = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.n_kv_heads = cfg["n_heads"]
        self.head_dim = self.d // self.n_heads
        self.n_layers = cfg["n_layers"]
        self.vocab_size = cfg["vocab_size"]
        self.context_length = cfg["context_length"]
        self.tied_lm_head = True
        self.wte = nn.Embedding(cfg["vocab_size"], self.d)
        self.wpe = nn.Embedding(cfg["context_length"], self.d)
        self.h = nn.ModuleList([GPT2Block(self.d, self.n_heads) for _ in range(self.n_layers)])
        self.ln_f = LayerNorm(self.d, eps=1e-5)
        self.final_norm = self.ln_f
        self.to(dtype)

    def _lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.wte.weight)

    def _embed(self, ids):
        return self.wte(ids)

    def _run_blocks(self, x, position_ids, cache, block_keys, capture, use_cache):
        B, T, _ = x.shape
        x = x + self.wpe(position_ids)
        t_cache = cache.length if cache is not None else 0
        t_k = t_cache + T
        allowed = causal_mask(T, t_k, x.device)[None, None]
        if block_keys is not None:
            if block_keys.dim() == 2:
                bk = block_keys[:, None, None, :]
                block_list = [bk] * self.n_layers
            elif block_keys.dim() == 3:
                block_list = [block_keys[:, None, :, :]] * self.n_layers
            elif block_keys.dim() == 4:
                block_list = [block_keys[i] for i in range(self.n_layers)]
            else:
                raise ValueError("bad block_keys rank")
        else:
            block_list = [None] * self.n_layers
        c = cache if cache is not None else (KVCache(self.n_layers) if use_cache else None)
        for i, blk in enumerate(self.h):
            bl = block_list[i]
            allowed_i = allowed if bl is None else allowed & (~bl[:, :, None, :])
            x = blk(x, allowed_i, None, c, i, capture)
        if c is not None:
            c.length = t_k
            c.pos = position_ids if c.pos is None else torch.cat((c.pos, position_ids), dim=1)
        return x


# ----------------------------------------------------------------------------- Qwen3
def _make_qwen3_attn_forward(att, x, allowed, block, cache, layer_idx, cos, sin, capture, gqa_expand=True):
    B, T, _ = x.shape
    q = att.W_query(x).view(B, T, att.num_heads, att.head_dim).transpose(1, 2)
    k = att.W_key(x).view(B, T, att.num_kv_groups, att.head_dim).transpose(1, 2)
    v = att.W_value(x).view(B, T, att.num_kv_groups, att.head_dim).transpose(1, 2)
    if att.q_norm is not None:
        q = att.q_norm(q)
        k = att.k_norm(k)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    if cache is not None:
        k, v = cache.append(layer_idx, k, v)
    kr = k.repeat_interleave(att.group_size, dim=1)
    vr = v.repeat_interleave(att.group_size, dim=1)
    scores = (q @ kr.transpose(-1, -2)) * att.scaling
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    out = probs @ vr
    out = out.transpose(1, 2).contiguous().view(B, T, att.d_out)
    out = att.out_proj(out)
    if capture is not None:
        if "attn" in capture:
            capture["attn"].append(probs.detach())
        if "qkv" in capture:
            capture["qkv"].append((q.detach(), k.detach(), v.detach()))
    return out, k, v


class Qwen3GQA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg["n_heads"]
        self.num_kv_groups = cfg["n_kv_groups"]
        self.group_size = self.num_heads // self.num_kv_groups
        self.head_dim = cfg["head_dim"]
        self.d_out = self.num_heads * self.head_dim
        d_in = cfg["emb_dim"]
        dt = cfg.get("dtype", torch.bfloat16)
        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dt)
        self.W_key = nn.Linear(d_in, self.num_kv_groups * self.head_dim, bias=False, dtype=dt)
        self.W_value = nn.Linear(d_in, self.num_kv_groups * self.head_dim, bias=False, dtype=dt)
        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dt)
        if cfg.get("qk_norm", True):
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.get("rms_eps", 1e-6), mode="qwen3")
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.get("rms_eps", 1e-6), mode="qwen3")
        else:
            self.q_norm = self.k_norm = None
        self.scaling = self.head_dim ** -0.5

    def forward(self, x, allowed, cache, layer_idx, cos, sin, capture=None):
        return _make_qwen3_attn_forward(self, x, allowed, None, cache, layer_idx, cos, sin, capture)[0]


class Qwen3MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dt = cfg.get("dtype", torch.bfloat16)
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False, dtype=dt)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False, dtype=dt)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False, dtype=dt)

    def forward(self, x):
        return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))


class Qwen3Block(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        dt = cfg.get("dtype", torch.bfloat16)
        self.norm1 = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_eps", 1e-6), mode="qwen3")
        self.norm2 = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_eps", 1e-6), mode="qwen3")
        self.att = Qwen3GQA(cfg)
        self.ff = Qwen3MLP(cfg)

    def forward(self, x, allowed, cache, layer_idx, cos, sin, capture=None):
        x = x + self.att(self.norm1(x), allowed, cache, layer_idx, cos, sin, capture)
        x = x + self.ff(self.norm2(x))
        return x


class Qwen3Model(ScratchLM):
    kind = "qwen3"

    def __init__(self, cfg: dict, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        cfg = dict(cfg)
        cfg["dtype"] = dtype
        self.cfg = cfg
        self.dtype = dtype
        self.n_layers = cfg["n_layers"]
        self.n_heads = cfg["n_heads"]
        self.n_kv_heads = cfg["n_kv_groups"]
        self.head_dim = cfg["head_dim"]
        self.vocab_size = cfg["vocab_size"]
        self.context_length = cfg.get("context_length", 32768)
        self.tied_lm_head = bool(cfg.get("tie_embeddings", True))
        dt = cfg.get("dtype", torch.bfloat16)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=dt)
        self.trf_blocks = nn.ModuleList([Qwen3Block(cfg, i) for i in range(self.n_layers)])
        self.final_norm = RMSNorm(cfg["emb_dim"], eps=cfg.get("rms_eps", 1e-6), mode="qwen3")
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=dt)
        if self.tied_lm_head:
            self.out_head.weight = self.tok_emb.weight
        self.inv_freq = rope_inv_freq(self.head_dim, cfg.get("rope_base", 1_000_000.0))
        self.register_buffer("_inv_freq_buf", self.inv_freq, persistent=False)

    def _embed(self, ids):
        return self.tok_emb(ids)

    def _run_blocks(self, x, position_ids, cache, block_keys, capture, use_cache):
        B, T, _ = x.shape
        cos, sin = rope_cos_sin(self.inv_freq.to(x.device), position_ids)
        t_cache = cache.length if cache is not None else 0
        t_k = t_cache + T
        allowed = causal_mask(T, t_k, x.device)[None, None]
        block_list = _block_list(block_keys, self.n_layers, B, self.n_kv_heads, t_k)
        c = cache if cache is not None else (KVCache(self.n_layers) if use_cache else None)
        for i, blk in enumerate(self.trf_blocks):
            bl = block_list[i]
            allowed_i = allowed if bl is None else allowed & (~bl[:, :, None, :])
            x = blk(x, allowed_i, c, i, cos, sin, capture)
        if c is not None:
            c.length = t_k
            c.pos = position_ids if c.pos is None else torch.cat((c.pos, position_ids), dim=1)
        return x


def _block_list(block_keys, n_layers, B, n_kv_heads, t_k):
    if block_keys is None:
        return [None] * n_layers
    if not isinstance(block_keys, (list, tuple)):
        block_keys = [block_keys] * n_layers if block_keys.dim() <= 3 else block_keys
    out = []
    if isinstance(block_keys, torch.Tensor) and block_keys.dim() == 4:
        for i in range(n_layers):
            b = block_keys[i]
            if b.shape[1] == 1 and n_kv_heads > 1:
                b = b.expand(-1, n_kv_heads, -1, -1)
            out.append(b)
        return out
    for b in block_keys:
        if b is None:
            out.append(None)
            continue
        if b.dim() == 1:
            b = b[None, None, None, :].expand(B, 1, 1, -1)
        elif b.dim() == 2:
            b = b[:, None, None, :]
        elif b.dim() == 3:
            b = b[:, None, :, :]
        if b.shape[1] == 1 and n_kv_heads > 1:
            b = b.expand(-1, n_kv_heads, -1, -1)
        out.append(b)
    return out


# ----------------------------------------------------------------------------- Gemma3
class Gemma3GQA(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        dt = cfg.get("dtype", torch.bfloat16)
        self.num_heads = cfg["n_heads"]
        self.num_kv_groups = cfg["n_kv_groups"]
        self.group_size = self.num_heads // self.num_kv_groups
        self.head_dim = cfg["head_dim"]
        self.d_out = self.num_heads * self.head_dim
        d_in = cfg["emb_dim"]
        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dt)
        self.W_key = nn.Linear(d_in, self.num_kv_groups * self.head_dim, bias=False, dtype=dt)
        self.W_value = nn.Linear(d_in, self.num_kv_groups * self.head_dim, bias=False, dtype=dt)
        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dt)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6, mode="gemma")
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6, mode="gemma")
        self.scaling = (cfg.get("query_pre_attn_scalar") or self.head_dim) ** -0.5
        self.layer_idx = layer_idx
        self.is_sliding = cfg["layer_types"][layer_idx] == "sliding_attention"
        self.sliding_window = cfg.get("sliding_window", 512) if self.is_sliding else None

    def forward(self, x, allowed_full, cache, layer_idx, cos, sin, capture=None, pos=None):
        B, T, _ = x.shape
        q = self.W_query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(B, T, self.num_kv_groups, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(B, T, self.num_kv_groups, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if cache is not None:
            k_full, v_full = cache.append(layer_idx, k, v)
        else:
            k_full, v_full = k, v
        allowed = allowed_full
        kr = k_full.repeat_interleave(self.group_size, dim=1)
        vr = v_full.repeat_interleave(self.group_size, dim=1)
        scores = (q @ kr.transpose(-1, -2)) * self.scaling
        scores = scores.masked_fill(~allowed, float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = probs @ vr
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_out)
        out = self.out_proj(out)
        if capture is not None:
            if "attn" in capture:
                capture["attn"].append(probs.detach())
            if "qkv" in capture:
                capture["qkv"].append((q.detach(), k.detach(), v.detach()))
        return out, k, v


class Gemma3Block(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6, mode="gemma")
        self.post_attention_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6, mode="gemma")
        self.pre_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6, mode="gemma")
        self.post_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6, mode="gemma")
        self.att = Gemma3GQA(cfg, layer_idx)
        dt = cfg.get("dtype", torch.bfloat16)
        self.ff = nn.Module()
        self.ff.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False, dtype=dt)
        self.ff.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False, dtype=dt)
        self.ff.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False, dtype=dt)

    def mlp(self, x):
        return self.ff.fc3(F.gelu(self.ff.fc1(x), approximate="tanh") * self.ff.fc2(x))

    def forward(self, x, allowed, cache, layer_idx, cos, sin, capture=None, pos=None):
        res = x
        h = self.input_layernorm(x)
        h, _, _ = self.att(h, allowed, cache, layer_idx, cos, sin, capture, pos=pos)
        h = self.post_attention_layernorm(h)
        x = res + h
        res = x
        h = self.mlp(self.pre_feedforward_layernorm(x))
        h = self.post_feedforward_layernorm(h)
        x = res + h
        return x


class Gemma3Model(ScratchLM):
    kind = "gemma3"

    def __init__(self, cfg: dict, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        cfg = dict(cfg)
        cfg["dtype"] = dtype
        self.cfg = cfg
        self.dtype = dtype
        self.n_layers = cfg["n_layers"]
        self.n_heads = cfg["n_heads"]
        self.n_kv_heads = cfg["n_kv_groups"]
        self.head_dim = cfg["head_dim"]
        self.vocab_size = cfg["vocab_size"]
        self.context_length = cfg.get("context_length", 32768)
        self.sliding_window = cfg.get("sliding_window", 512)
        self.tied_lm_head = True
        dt = dtype
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=dt)
        self.blocks = nn.ModuleList([Gemma3Block(cfg, i) for i in range(self.n_layers)])
        self.final_norm = RMSNorm(cfg["emb_dim"], eps=1e-6, mode="gemma")
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=dt)
        self.out_head.weight = self.tok_emb.weight
        self.register_buffer("emb_scale", torch.tensor(cfg["emb_dim"] ** 0.5, dtype=dt), persistent=False)
        self.inv_freq_local = rope_inv_freq(self.head_dim, cfg.get("rope_local_base", 10_000.0))
        self.inv_freq_global = rope_inv_freq(self.head_dim, cfg.get("rope_base", 1_000_000.0))
        self.register_buffer("_inv_l", self.inv_freq_local, persistent=False)
        self.register_buffer("_inv_g", self.inv_freq_global, persistent=False)

    def _embed(self, ids):
        return self.tok_emb(ids) * self.emb_scale

    def _run_blocks(self, x, position_ids, cache, block_keys, capture, use_cache):
        B, T, _ = x.shape
        t_cache = cache.length if cache is not None else 0
        t_k = t_cache + T
        pos_all = position_ids
        if cache is not None and t_cache > 0:
            if getattr(cache, "pos", None) is not None:
                pos_all = torch.cat([cache.pos, position_ids], dim=1)
            else:
                pos_all = torch.cat([torch.arange(t_cache, device=x.device)[None].expand(B, -1), position_ids], dim=1)
        cos_l, sin_l = rope_cos_sin(self.inv_freq_local.to(x.device), position_ids)
        cos_g, sin_g = rope_cos_sin(self.inv_freq_global.to(x.device), position_ids)
        base_allowed = causal_mask(T, t_k, x.device)[None, None]  # [1,1,T,Tk]
        block_list = _block_list(block_keys, self.n_layers, B, self.n_kv_heads, t_k)
        c = cache if cache is not None else (KVCache(self.n_layers) if use_cache else None)
        # sliding-window mask from absolute positions
        q_pos = pos_all[:, t_k - T:]  # [B, T]
        dist = q_pos[:, :, None] - pos_all[:, None, :]  # [B, T, Tk]
        sliding_ok = dist < self.sliding_window
        sliding_ok = sliding_ok[:, None]  # [B,1,T,Tk]
        for i, blk in enumerate(self.blocks):
            is_sliding = blk.att.is_sliding
            allowed_i = base_allowed & sliding_ok if is_sliding else base_allowed
            bl = block_list[i]
            if bl is not None:
                allowed_i = allowed_i & (~bl[:, :, None, :])
            cos, sin = (cos_l, sin_l) if is_sliding else (cos_g, sin_g)
            x = blk(x, allowed_i, c, i, cos, sin, capture, pos=position_ids)
        if c is not None:
            c.length = t_k
            c.pos = pos_all
        return x


# ----------------------------------------------------------------------------- weight loading
def _load_safetensors(model_dir: Path) -> dict:
    from safetensors.torch import load_file

    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {model_dir}")
    sd = {}
    for f in files:
        part = load_file(str(f))
        sd.update(part)
    return sd


def _assign(layer: nn.Parameter, tensor: torch.Tensor, name: str):
    if tuple(layer.shape) != tuple(tensor.shape):
        raise ValueError(f"shape mismatch {name}: model {tuple(layer.shape)} vs ckpt {tuple(tensor.shape)}")
    with torch.no_grad():
        layer.copy_(tensor.to(dtype=layer.dtype))


import contextlib


@contextlib.contextmanager
def _fast_init():
    """Skip expensive random initialisation: every weight is overwritten by the loader."""
    old_e, old_l = nn.Embedding.reset_parameters, nn.Linear.reset_parameters
    nn.Embedding.reset_parameters = lambda self: None
    nn.Linear.reset_parameters = lambda self: None
    try:
        yield
    finally:
        nn.Embedding.reset_parameters = old_e
        nn.Linear.reset_parameters = old_l


def qwen3_cfg_from_hf(cfg_json: dict) -> dict:
    if "text_config" in cfg_json:
        cfg_json = cfg_json["text_config"]
    head_dim = cfg_json.get("head_dim") or cfg_json["hidden_size"] // cfg_json["num_attention_heads"]
    return {
        "vocab_size": cfg_json["vocab_size"],
        "context_length": cfg_json.get("max_position_embeddings", 32768),
        "emb_dim": cfg_json["hidden_size"],
        "n_heads": cfg_json["num_attention_heads"],
        "n_layers": cfg_json["num_hidden_layers"],
        "hidden_dim": cfg_json["intermediate_size"],
        "head_dim": head_dim,
        "n_kv_groups": cfg_json["num_key_value_heads"],
        "qk_norm": True,
        "rope_base": cfg_json.get("rope_theta", 1_000_000.0),
        "rms_eps": cfg_json.get("rms_norm_eps", 1e-6),
        "tie_embeddings": cfg_json.get("tie_word_embeddings", True),
    }


def load_qwen3(model_dir: str | Path, dtype=torch.bfloat16) -> Tuple[Qwen3Model, dict]:
    model_dir = Path(model_dir)
    cfg_json = json.loads((model_dir / "config.json").read_text())
    cfg = qwen3_cfg_from_hf(cfg_json)
    with _fast_init():
        model = Qwen3Model(cfg, dtype=dtype)
    sd = _load_safetensors(model_dir)
    _assign(model.tok_emb.weight, sd["model.embed_tokens.weight"], "embed")
    for l in range(cfg["n_layers"]):
        b = model.trf_blocks[l]
        p = f"model.layers.{l}"
        _assign(b.norm1.weight, sd[f"{p}.input_layernorm.weight"], "norm1")
        _assign(b.norm2.weight, sd[f"{p}.post_attention_layernorm.weight"], "norm2")
        _assign(b.att.W_query.weight, sd[f"{p}.self_attn.q_proj.weight"], "q")
        _assign(b.att.W_key.weight, sd[f"{p}.self_attn.k_proj.weight"], "k")
        _assign(b.att.W_value.weight, sd[f"{p}.self_attn.v_proj.weight"], "v")
        _assign(b.att.out_proj.weight, sd[f"{p}.self_attn.o_proj.weight"], "o")
        _assign(b.att.q_norm.weight, sd[f"{p}.self_attn.q_norm.weight"], "qnorm")
        _assign(b.att.k_norm.weight, sd[f"{p}.self_attn.k_norm.weight"], "knorm")
        _assign(b.ff.fc1.weight, sd[f"{p}.mlp.gate_proj.weight"], "gate")
        _assign(b.ff.fc2.weight, sd[f"{p}.mlp.up_proj.weight"], "up")
        _assign(b.ff.fc3.weight, sd[f"{p}.mlp.down_proj.weight"], "down")
    _assign(model.final_norm.weight, sd["model.norm.weight"], "final_norm")
    if not model.tied_lm_head and "lm_head.weight" not in sd:
        raise ValueError("missing untied Qwen output weights")
    if "lm_head.weight" in sd:
        _assign(model.out_head.weight, sd["lm_head.weight"], "lm_head")
    return model.to(dtype), cfg


def gemma3_cfg_from_hf(cfg_json: dict) -> dict:
    if "text_config" in cfg_json:
        cfg_json = cfg_json["text_config"]
    n_layers = cfg_json["num_hidden_layers"]
    pattern = cfg_json.get("sliding_window_pattern", 6)
    layer_types = cfg_json.get("layer_types")
    if layer_types is None:
        layer_types = ["full_attention" if (i % pattern == pattern - 1) else "sliding_attention" for i in range(n_layers)]
    return {
        "vocab_size": cfg_json["vocab_size"],
        "context_length": cfg_json.get("max_position_embeddings", 32768),
        "emb_dim": cfg_json["hidden_size"],
        "n_heads": cfg_json["num_attention_heads"],
        "n_layers": n_layers,
        "hidden_dim": cfg_json["intermediate_size"],
        "head_dim": cfg_json.get("head_dim") or cfg_json["hidden_size"] // cfg_json["num_attention_heads"],
        "n_kv_groups": cfg_json["num_key_value_heads"],
        "qk_norm": True,
        "rope_local_base": cfg_json.get("rope_local_base_freq", 10_000.0),
        "rope_base": cfg_json.get("rope_theta", 1_000_000.0),
        "sliding_window": cfg_json.get("sliding_window", 512),
        "query_pre_attn_scalar": cfg_json.get("query_pre_attn_scalar"),
        "layer_types": layer_types,
        "rms_eps": cfg_json.get("rms_norm_eps", 1e-6),
    }


def load_gemma3(model_dir: str | Path, dtype=torch.bfloat16) -> Tuple[Gemma3Model, dict]:
    model_dir = Path(model_dir)
    cfg_json = json.loads((model_dir / "config.json").read_text())
    cfg = gemma3_cfg_from_hf(cfg_json)
    with _fast_init():
        model = Gemma3Model(cfg, dtype=dtype)
    sd = _load_safetensors(model_dir)
    _assign(model.tok_emb.weight, sd["model.embed_tokens.weight"], "embed")
    for l in range(cfg["n_layers"]):
        b = model.blocks[l]
        p = f"model.layers.{l}"
        _assign(b.input_layernorm.weight, sd[f"{p}.input_layernorm.weight"], "in_ln")
        _assign(b.post_attention_layernorm.weight, sd[f"{p}.post_attention_layernorm.weight"], "post_attn_ln")
        _assign(b.pre_feedforward_layernorm.weight, sd[f"{p}.pre_feedforward_layernorm.weight"], "pre_ffn_ln")
        _assign(b.post_feedforward_layernorm.weight, sd[f"{p}.post_feedforward_layernorm.weight"], "post_ffn_ln")
        _assign(b.att.W_query.weight, sd[f"{p}.self_attn.q_proj.weight"], "q")
        _assign(b.att.W_key.weight, sd[f"{p}.self_attn.k_proj.weight"], "k")
        _assign(b.att.W_value.weight, sd[f"{p}.self_attn.v_proj.weight"], "v")
        _assign(b.att.out_proj.weight, sd[f"{p}.self_attn.o_proj.weight"], "o")
        _assign(b.att.q_norm.weight, sd[f"{p}.self_attn.q_norm.weight"], "qnorm")
        _assign(b.att.k_norm.weight, sd[f"{p}.self_attn.k_norm.weight"], "knorm")
        _assign(b.ff.fc1.weight, sd[f"{p}.mlp.gate_proj.weight"], "gate")
        _assign(b.ff.fc2.weight, sd[f"{p}.mlp.up_proj.weight"], "up")
        _assign(b.ff.fc3.weight, sd[f"{p}.mlp.down_proj.weight"], "down")
    _assign(model.final_norm.weight, sd["model.norm.weight"], "final_norm")
    if "lm_head.weight" in sd:
        _assign(model.out_head.weight, sd["lm_head.weight"], "lm_head")
    return model.to(dtype), cfg


def gpt2_cfg_from_hf(cfg_json: dict) -> dict:
    return {
        "vocab_size": cfg_json["vocab_size"],
        "context_length": cfg_json.get("n_positions", 1024),
        "emb_dim": cfg_json["n_embd"],
        "n_heads": cfg_json["n_head"],
        "n_layers": cfg_json["n_layer"],
    }


def load_gpt2(model_dir: str | Path, dtype=torch.float32) -> Tuple[GPT2Model, dict]:
    model_dir = Path(model_dir)
    cfg_json = json.loads((model_dir / "config.json").read_text())
    cfg = gpt2_cfg_from_hf(cfg_json)
    with _fast_init():
        model = GPT2Model(cfg, dtype=dtype)
    sd = _load_safetensors(model_dir)
    _assign(model.wte.weight, sd["wte.weight"], "wte")
    _assign(model.wpe.weight, sd["wpe.weight"], "wpe")
    for l in range(cfg["n_layers"]):
        b = model.h[l]
        p = f"h.{l}"
        _assign(b.ln_1.weight, sd[f"{p}.ln_1.weight"], "ln1w")
        _assign(b.ln_1.bias, sd[f"{p}.ln_1.bias"], "ln1b")
        _assign(b.ln_2.weight, sd[f"{p}.ln_2.weight"], "ln2w")
        _assign(b.ln_2.bias, sd[f"{p}.ln_2.bias"], "ln2b")
        # HF Conv1D weights are [in, out]
        _assign(b.attn.c_attn.weight, sd[f"{p}.attn.c_attn.weight"].T.contiguous(), "c_attn_w")
        _assign(b.attn.c_attn.bias, sd[f"{p}.attn.c_attn.bias"], "c_attn_b")
        _assign(b.attn.c_proj.weight, sd[f"{p}.attn.c_proj.weight"].T.contiguous(), "c_proj_w")
        _assign(b.attn.c_proj.bias, sd[f"{p}.attn.c_proj.bias"], "c_proj_b")
        _assign(b.mlp[0].weight, sd[f"{p}.mlp.c_fc.weight"].T.contiguous(), "c_fc_w")
        _assign(b.mlp[0].bias, sd[f"{p}.mlp.c_fc.bias"], "c_fc_b")
        _assign(b.mlp[2].weight, sd[f"{p}.mlp.c_proj.weight"].T.contiguous(), "mlp_proj_w")
        _assign(b.mlp[2].bias, sd[f"{p}.mlp.c_proj.bias"], "mlp_proj_b")
    _assign(model.ln_f.weight, sd["ln_f.weight"], "lnf_w")
    _assign(model.ln_f.bias, sd["ln_f.bias"], "lnf_b")
    return model.to(dtype), cfg


# ----------------------------------------------------------------------------- registry
MODELS = {
    "qwen3": load_qwen3,
    "gemma3": load_gemma3,
    "gpt2": load_gpt2,
}


def resolve_model_dir(repo_id: str) -> Path:
    """Resolve only local, complete snapshots. Do not fetch weights in an API request."""
    from huggingface_hub import try_to_load_from_cache
    from ..config import get_settings

    hub = get_settings().hf_home / "hub"
    folder = hub / "gemma-4-E4B-it"
    if repo_id != "google/gemma-4-E4B-it" or not (folder / "config.json").is_file():
        config = try_to_load_from_cache(repo_id, "config.json", cache_dir=hub)
        if not isinstance(config, str):
            raise FileNotFoundError(f"missing local config: {repo_id}")
        folder = Path(config).parent
    required = {"config.json"}
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards:
            raise ValueError("empty checkpoint index")
        required.update(shards)
    else:
        required.add("model.safetensors")
    if not all((folder / f).is_file() for f in required) or not any(
        (folder / f).is_file() for f in ("tokenizer.json", "tokenizer.model")
    ):
        raise FileNotFoundError(f"incomplete local checkpoint: {repo_id}")
    return folder


def model_kind(repo_id: str) -> str:
    from .extra_models import EXTRA_MODELS
    from .hybrid_models import HYBRID_SPECS

    if repo_id in EXTRA_MODELS:
        return "extra"
    if repo_id in HYBRID_SPECS:
        return "hybrid"
    name = repo_id.lower()
    if "qwen3" in name and "qwen3.5" not in name:
        return "qwen3"
    if "gemma3" in name or "gemma-3" in name:
        return "gemma3"
    if name.startswith("gpt2") or "gpt-2" in name:
        return "gpt2"
    raise ValueError(f"unknown model kind for {repo_id}")


def load_model(repo_id: str, dtype=None):
    kind = model_kind(repo_id)
    model_dir = resolve_model_dir(repo_id)
    if dtype is None:
        dtype = torch.float32 if kind == "gpt2" else torch.bfloat16
    from .extra_models import load_extra
    from .hybrid_models import load_hybrid

    loaders = {**MODELS, "extra": load_extra, "hybrid": load_hybrid}
    model, cfg = loaders[kind](model_dir, dtype=dtype)
    model.eval()
    model.repo_id = repo_id
    model.model_dir = model_dir
    return model, cfg
