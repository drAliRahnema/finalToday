"""Text decoders based on Sebastian Raschka's LLMs-from-scratch ch05/16 and 17.

Reference: 656b1a9b5127056133a8730bd94537b0c52ce320 (Apache-2.0). Changes:
explicit positions, policy captures, engine cache and checkpoint-native names.
Inference requires neither Transformers, notebook execution nor network access.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .kv_cache import KVCache
from .models_scratch import ScratchLM, apply_rope, causal_mask, rope_cos_sin, rope_inv_freq

LOG = logging.getLogger(__name__)
Config = dict[str, Any]
Pair = tuple[Tensor, Tensor]
FULL, LOCAL, LINEAR = "full_attention", "sliding_attention", "linear_attention"

HYBRID_SPECS: dict[str, Config] = {
    "Qwen/Qwen3.5-2B": {
        "id": "Qwen/Qwen3.5-2B", "name": "Qwen3.5-2B", "family": "qwen3.5",
        "family_label_en": "Qwen3.5 (LLMs-from-scratch ch05/16)",
        "family_label_fa": "مدل Qwen3.5 (فصل ۵، بخش ۱۶)", "params": "2B",
        "params_num": 1_881_825_088,
        "hidden_size": 2048, "intermediate_size": 6144, "num_layers": 24,
        "num_heads": 8, "num_kv_heads": 2, "head_dim": 256, "vocab_size": 248320,
        "context_length": 262144, "rope_base": 10_000_000.0, "rope_local_base": None,
        "sliding_window": None, "query_pre_attn_scalar": 256, "tie_embeddings": True,
        "norm": "RMSNorm (1+w)", "activation": "SiLU (SwiGLU)",
        "layer_types": ([LINEAR] * 3 + [FULL]) * 6, "num_attention_layers": 6,
        "partial_rotary_factor": 0.25, "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 16,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "description_en": "18 recurrent GatedDeltaNet blocks and 6 gated GQA blocks with partial RoPE.",
        "description_fa": "مدل ۱۸ لایهٔ بازگشتی GatedDeltaNet و ۶ لایهٔ توجه سراسری با چرخش بخشی از هر سر دارد.",
    },
    "google/gemma-4-E4B-it": {
        "id": "google/gemma-4-E4B-it", "name": "Gemma-4-E4B-it", "family": "gemma4",
        "family_label_en": "Gemma 4 (LLMs-from-scratch ch05/17)",
        "family_label_fa": "مدل Gemma 4 (فصل ۵، بخش ۱۷)", "params": "E4B",
        "params_num": 7_463_013_376,
        "hidden_size": 2560, "intermediate_size": 10240, "num_layers": 42,
        "num_heads": 8, "num_kv_heads": 2, "head_dim": 256, "global_head_dim": 512,
        "vocab_size": 262144, "context_length": 131072, "rope_base": 1_000_000.0,
        "rope_local_base": 10_000.0, "sliding_window": 512, "query_pre_attn_scalar": 1,
        "tie_embeddings": True, "norm": "RMSNorm (w)", "activation": "GeGLU (tanh)",
        "layer_types": ([LOCAL] * 5 + [FULL]) * 7, "num_attention_layers": 42,
        "num_kv_shared_layers": 18, "hidden_size_per_layer_input": 256,
        "vocab_size_per_layer_input": 262144, "final_logit_softcapping": 30.0,
        "partial_rotary_factor": 0.25, "use_double_wide_mlp": False,
        "description_en": "Dense text decoder with per-layer embeddings, local/global GQA and 18 KV-sharing layers.",
        "description_fa": "مدل برای هر لایه embedding جداگانه دارد. ۱۸ لایهٔ پایانی از کلید و مقدار لایه‌های قبلی استفاده می‌کنند.",
    },
}


def _config(raw: Config) -> Config:
    """Accept both multimodal and text-only HF configs; expose scratch aliases."""
    c = dict(raw.get("text_config", raw))
    kind = c.get("model_type", raw.get("model_type", "")).removesuffix("_text")
    if kind not in ("qwen3_5", "gemma4") or c.get("enable_moe_block") or c.get("num_experts"):
        raise ValueError(f"Unsupported dense text model: {kind}")
    gemma = kind == "gemma4"
    if (c.get("attention_bias") or c.get("attention_k_eq_v") or not c.get("attn_output_gate", True)
            or c.get("use_bidirectional_attention") == "all" or raw.get("quantization_config")):
        raise ValueError("Unsupported attention or quantization variant")
    layers = c["layer_types"]
    n = c["num_hidden_layers"]
    if len(layers) != n or FULL not in layers or set(layers) - {FULL, LOCAL if gemma else LINEAR}:
        raise ValueError(f"Invalid {kind} layer_types")
    if gemma:
        # Transformers 5.20 serializes global_head_dim as per-index overrides.
        overrides = c.get("per_layer_config") or {}
        full = overrides.get(str(layers.index(FULL)), {})
        c.setdefault("global_head_dim", full.get("head_dim", c["head_dim"]))
        for i, layer_type in enumerate(layers):
            dims = overrides.get(str(i), {})
            width = c["global_head_dim"] if layer_type == FULL else c["head_dim"]
            if (dims.get("head_dim", width) != width or
                    dims.get("num_key_value_heads", c["num_key_value_heads"]) != c["num_key_value_heads"]):
                raise ValueError(f"Unsupported Gemma head layout at layer {i}")
        producers = n - c.get("num_kv_shared_layers", 0)
        if not 0 < producers <= n or set(layers[producers:]) - set(layers[:producers]):
            raise ValueError("Gemma shared attention has no matching KV producer")
    if c["num_attention_heads"] % c["num_key_value_heads"]:
        raise ValueError("Invalid GQA head ratio")
    rope = c.get("rope_parameters") or {}
    global_rope = rope.get(FULL, {}) if gemma else rope
    local_rope = rope.get(LOCAL, {})
    rotation = "proportional" if gemma else "default"
    if global_rope.get("rope_type", rotation) != rotation or local_rope.get("rope_type", "default") != "default":
        raise ValueError("Unsupported rotary embedding variant")
    c.update(
        family="gemma4" if gemma else "qwen3.5", emb_dim=c["hidden_size"],
        hidden_dim=c["intermediate_size"], n_layers=n, n_heads=c["num_attention_heads"],
        n_kv_groups=c["num_key_value_heads"], context_length=c["max_position_embeddings"],
        num_attention_layers=n - layers.count(LINEAR), rms_eps=c.get("rms_norm_eps", 1e-6),
        tie_embeddings=c.get("tie_word_embeddings", raw.get("tie_word_embeddings", True)),
        rope_base=global_rope.get("rope_theta", 1e6 if gemma else 1e7),
        rope_local_base=local_rope.get("rope_theta", 1e4),
        partial_rotary_factor=global_rope.get("partial_rotary_factor", 0.25),
    )
    return c


class _Norm(nn.Module):
    """Gemma 4 uses a direct multiplier; Qwen 3.5 stores an offset from one."""

    def __init__(self, size: int, c: Config, *, scale: bool = True) -> None:
        super().__init__()
        self.eps = c["rms_eps"]
        self.offset = c["family"] == "qwen3.5"
        self.weight = nn.Parameter(torch.full((size,), 0.0 if self.offset else 1.0)) if scale else None

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        variance = y.square().mean(-1, keepdim=True) + self.eps
        y = y * (variance.rsqrt() if self.offset else variance.pow(-0.5))
        if self.weight is not None:
            y = y * (1 + self.weight.float() if self.offset else self.weight.float())
        return y.to(x.dtype)


class _MLP(nn.Module):
    def __init__(self, c: Config, shared: bool) -> None:
        super().__init__()
        self.gemma = c["family"] == "gemma4"
        d = c["emb_dim"]
        width = c["hidden_dim"] * (2 if shared and c.get("use_double_wide_mlp") else 1)
        self.gate_proj = nn.Linear(d, width, bias=False)
        self.up_proj = nn.Linear(d, width, bias=False)
        self.down_proj = nn.Linear(width, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.gate_proj(x)
        gate = F.gelu(gate, approximate="tanh") if self.gemma else F.silu(gate)
        return self.down_proj(gate * self.up_proj(x))


def _chunk_gated_delta(q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, beta: Tensor,
                        initial_state: Tensor | None, chunk_size: int = 64
                        ) -> tuple[Tensor, Tensor]:
    """Apply the gated delta rule in chunks (same recurrence, fewer GPU launches).

    q, k: [B, T, H, Dk] (already L2-normalised and q scaled); v: [B, T, H, Dv];
    log_decay and beta: [B, T, H]; initial_state: [B, H, Dk, Dv] float32.
    """
    b, t, h, dk = k.shape
    dv = v.shape[-1]
    if t < 16:
        output, state = [], (torch.zeros(b, h, dk, dv, dtype=torch.float32, device=q.device)
                             if initial_state is None else initial_state.float())
        decay = log_decay.float().exp()
        for i in range(t):
            key = k[:, i, :, :, None].float()
            state = state * decay[:, i, :, None, None]
            error = v[:, i].float() - (state * key).sum(-2)
            state = state + key * (error * beta[:, i, :, None].float()).unsqueeze(-2)
            output.append((state * q[:, i, :, :, None].float()).sum(-2))
        return torch.stack(output, 1), state

    # Move heads next to batch once; all chunk work stays in float32 like the reference.
    qf = q.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
    kf = k.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
    vf = v.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
    bf = beta.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
    gf = log_decay.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
    pad = (chunk_size - t % chunk_size) % chunk_size
    qf, kf, vf = (F.pad(x, (0, 0, 0, pad)) for x in (qf, kf, vf))
    bf, gf = (F.pad(x, (0, pad)) for x in (bf, gf))
    total = t + pad
    chunks = total // chunk_size
    vb = vf * bf.unsqueeze(-1)
    kb = kf * bf.unsqueeze(-1)
    qf, kf, kb, vb = [x.reshape(b, h, -1, chunk_size, x.shape[-1]) for x in (qf, kf, kb, vb)]
    gf = gf.reshape(b, h, -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = gf.cumsum(dim=-1)
    pairwise = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (kb @ kf.transpose(-1, -2)) * pairwise
    attn = (qf @ kf.transpose(-1, -2)) * pairwise
    decayed_k = kb * cum.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut, vb, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, decayed_k, upper=False, unitriangular=True)
    state = (torch.zeros(b, h, dk, dv, dtype=torch.float32, device=q.device)
             if initial_state is None else initial_state.float())
    out = torch.zeros_like(new_v)
    qf = qf * cum.exp().unsqueeze(-1)
    kf = kf * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp().unsqueeze(-1).unsqueeze(-1)
    for i in range(chunks):
        correction = new_v[:, :, i] - k_cum[:, :, i] @ state
        out[:, :, i] = qf[:, :, i] @ state + attn[:, :, i] @ correction
        state = state * chunk_decay[:, :, i] + kf[:, :, i].transpose(-1, -2) @ correction
    out = out.reshape(b, h, total, dv)[:, :, :t].transpose(1, 2).contiguous()
    return out, state


class _GatedDeltaNet(nn.Module):
    """Chapter 5/16 recurrent rule, also used for multi-token prefill chunks."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        d = c["emb_dim"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.hk, self.hv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        if self.hv % self.hk:
            raise ValueError("Invalid GatedDeltaNet head ratio")
        self.kernel = c["linear_conv_kernel_dim"]
        self.eps = c["rms_eps"]
        channels = 2 * self.hk * self.dk + self.hv * self.dv
        self.in_proj_qkv = nn.Linear(d, channels, bias=False)
        self.in_proj_z = nn.Linear(d, self.hv * self.dv, bias=False)
        self.in_proj_a = nn.Linear(d, self.hv, bias=False)
        self.in_proj_b = nn.Linear(d, self.hv, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, self.kernel, groups=channels, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.hv))
        self.A_log = nn.Parameter(torch.zeros(self.hv))
        self.norm = nn.RMSNorm(self.dv, eps=self.eps)
        self.out_proj = nn.Linear(self.hv * self.dv, d, bias=False)

    def forward(self, x: Tensor, past: Pair | None) -> tuple[Tensor, Pair]:
        b, t, _ = x.shape
        mixed = self.in_proj_qkv(x).transpose(1, 2)
        if past is None:
            mixed = F.pad(mixed, (self.kernel - 1, 0))
            state = x.new_zeros(b, self.hv, self.dk, self.dv, dtype=torch.float32)
        else:
            history, state = past
            mixed = torch.cat((history, mixed), dim=-1)
        # Clone just the tail, never keep the entire prompt alive through a view.
        history = mixed[..., t:].detach().clone()
        qkv = F.silu(self.conv1d(mixed)).transpose(1, 2)
        q, k, v = qkv.split([self.hk * self.dk, self.hk * self.dk, self.hv * self.dv], -1)

        def unit(y: Tensor) -> Tensor:
            y = y.reshape(b, t, self.hk, self.dk).float()
            y = y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)
            return y.repeat_interleave(self.hv // self.hk, dim=2)

        q, k = unit(q) * self.dk ** -0.5, unit(k)
        v = v.reshape(b, t, self.hv, self.dv).float()
        beta = self.in_proj_b(x).sigmoid().float()
        log_decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        y_out, state = _chunk_gated_delta(q, k, v, log_decay, beta,
                                          None if past is None else state)

        y = y_out.to(x.dtype).float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        y = y.to(x.dtype) * self.norm.weight
        gated = y.flatten(2) * F.silu(self.in_proj_z(x).float())
        return self.out_proj(gated.to(x.dtype)), (history, state.detach())


def _rope(c: Config, kind: str, pos: Tensor) -> Pair:
    """Qwen rotates a prefix. Gemma global rotates pairs across the full width."""
    if kind == LOCAL:
        inv = rope_inv_freq(c["head_dim"], c["rope_local_base"], pos.device)
    elif c["family"] == "gemma4":
        dim = c["global_head_dim"]
        inv = rope_inv_freq(dim, c["rope_base"], pos.device)
        inv[int(dim * c["partial_rotary_factor"] / 2):] = 0
    else:
        dim = int(c["head_dim"] * c["partial_rotary_factor"])
        if not dim or dim % 2:
            raise ValueError("Qwen rotary dimension must be positive and even")
        inv = rope_inv_freq(dim, c["rope_base"], pos.device)
    return rope_cos_sin(inv, pos)


def _rotate(x: Tensor, angles: Pair) -> Tensor:
    width = angles[0].size(-1)
    rotated = apply_rope(x[..., :width], *angles)
    return rotated if width == x.size(-1) else torch.cat((rotated, x[..., width:]), -1)


class _Attention(nn.Module):
    """Real softmax GQA. Shared Gemma blocks own only the Q and output paths."""

    def __init__(self, c: Config, kind: str, shared: bool) -> None:
        super().__init__()
        self.gated = c["family"] == "qwen3.5"
        self.dim = c["head_dim"] if self.gated or kind == LOCAL else c["global_head_dim"]
        self.heads, self.kv_heads = c["n_heads"], c["n_kv_groups"]
        self.groups = self.heads // self.kv_heads
        self.scale = self.dim ** -0.5 if self.gated else 1.0
        d = c["emb_dim"]
        self.q_proj = nn.Linear(d, self.heads * self.dim * (2 if self.gated else 1), bias=False)
        self.q_norm = _Norm(self.dim, c)
        if not shared:
            self.k_proj = nn.Linear(d, self.kv_heads * self.dim, bias=False)
            self.v_proj = nn.Linear(d, self.kv_heads * self.dim, bias=False)
            self.k_norm = _Norm(self.dim, c)
            self.v_norm = nn.Identity() if self.gated else _Norm(self.dim, c, scale=False)
        self.o_proj = nn.Linear(self.heads * self.dim, d, bias=False)

    def project_kv(self, x: Tensor, angles: Pair) -> Pair:
        shape = (*x.shape[:2], self.kv_heads, self.dim)
        k = self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2)
        v = self.v_norm(self.v_proj(x).view(shape)).transpose(1, 2)
        return _rotate(k, angles), v

    def forward(self, x: Tensor, angles: Pair, kv: Pair, allowed: Tensor, out: Config) -> Tensor:
        k, v = kv
        q = self.q_proj(x).view(*x.shape[:2], self.heads, -1)
        if self.gated:
            q, gate = q.chunk(2, dim=-1)
        q = _rotate(self.q_norm(q).transpose(1, 2), angles)
        if "qkv" in out:
            out["qkv"].append((q.detach(), k.detach(), v.detach()))
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)
        if "attn" in out:
            scores = (q @ k.transpose(-2, -1)) * self.scale
            scores.masked_fill_(~allowed, -torch.inf)
            probs = scores.float().softmax(-1).to(q.dtype).masked_fill(~allowed, 0)
            out["attn"].append(probs.detach())
            y = probs @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, scale=self.scale)
        y = y.transpose(1, 2).flatten(2)
        if self.gated:
            y = y * gate.flatten(2).sigmoid()
        return self.o_proj(y)


class _Block(nn.Module):
    def __init__(self, c: Config, index: int) -> None:
        super().__init__()
        self.kind = c["layer_types"][index]
        self.gemma = c["family"] == "gemma4"
        self.shared = index >= c["n_layers"] - c.get("num_kv_shared_layers", 0)
        d = c["emb_dim"]
        self.input_layernorm = _Norm(d, c)
        self.post_attention_layernorm = _Norm(d, c)
        if self.kind == LINEAR:
            self.linear_attn = _GatedDeltaNet(c)
        else:
            self.self_attn = _Attention(c, self.kind, self.shared)
        self.mlp = _MLP(c, self.shared)
        if self.gemma:
            self.pre_feedforward_layernorm = _Norm(d, c)
            self.post_feedforward_layernorm = _Norm(d, c)
            self.register_buffer("layer_scalar", torch.ones(1))
            if width := c.get("hidden_size_per_layer_input"):
                self.per_layer_input_gate = nn.Linear(d, width, bias=False)
                self.per_layer_projection = nn.Linear(width, d, bias=False)
                self.post_per_layer_input_norm = _Norm(d, c)

    def forward(self, x: Tensor, mixed: Tensor, ple: Tensor | None) -> Tensor:
        if not self.gemma:
            x = x + mixed
            return x + self.mlp(self.post_attention_layernorm(x))
        x = x + self.post_attention_layernorm(mixed)
        x = x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))
        if ple is not None:
            gate = F.gelu(self.per_layer_input_gate(x), approximate="tanh")
            x = x + self.post_per_layer_input_norm(self.per_layer_projection(gate * ple))
        return x * self.layer_scalar


def _mask_keys(allowed: Tensor, blocked: Tensor, slot: int, att: _Attention) -> Tensor:
    """Expand global, per-head or per-layer key exclusions to query heads."""
    if blocked.ndim == 4:
        blocked = blocked[slot]
    if blocked.ndim == 2:
        blocked = blocked[:, None, :]
    if (blocked.ndim != 3 or blocked.dtype != torch.bool or blocked.size(-1) != allowed.size(-1)
            or blocked.size(1) not in (1, att.kv_heads, att.heads)):
        raise ValueError("Expected bool block_keys [B,K], [B,Hkv,K] or [L,B,Hkv,K]")
    if blocked.size(1) == att.kv_heads:
        blocked = blocked.repeat_interleave(att.groups, dim=1)
    return allowed & ~blocked.unsqueeze(2)


class HybridLM(ScratchLM):
    """Dense text-only model. Policy slots are distinct from decoder indices."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.kind = cfg["family"]
        self.n_layers = cfg["num_attention_layers"]
        self.n_heads, self.n_kv_heads = cfg["n_heads"], cfg["n_kv_groups"]
        self.head_dim, self.vocab_size = cfg["head_dim"], cfg["vocab_size"]
        self.context_length = cfg["context_length"]
        self.sliding_window = cfg.get("sliding_window")
        self.tied_lm_head = cfg["tie_embeddings"]
        self.attention_indices = tuple(i for i, kind in enumerate(cfg["layer_types"]) if kind != LINEAR)
        d = cfg["emb_dim"]
        self.embed_tokens = nn.Embedding(self.vocab_size, d)
        self.layers = nn.ModuleList(_Block(cfg, i) for i in range(cfg["n_layers"]))
        self.norm = _Norm(d, cfg)
        if not self.tied_lm_head:
            self.lm_head = nn.Linear(d, self.vocab_size, bias=False)
        self.ple_width = cfg.get("hidden_size_per_layer_input", 0)
        if self.ple_width:
            packed = self.ple_width * cfg["n_layers"]
            self.embed_tokens_per_layer = nn.Embedding(cfg["vocab_size_per_layer_input"], packed)
            self.per_layer_model_projection = nn.Linear(d, packed, bias=False)
            self.per_layer_projection_norm = _Norm(self.ple_width, cfg)

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    def _embed(self, ids: Tensor) -> Tensor:
        x = self.embed_tokens(ids)
        if self.kind == "gemma4":
            x = x * x.new_tensor(x.size(-1) ** 0.5)
        return x

    def _per_layer(self, ids: Tensor, x: Tensor) -> Tensor:
        shape = (*x.shape[:2], len(self.layers), self.ple_width)
        tokens = self.embed_tokens_per_layer(ids) * x.new_tensor(self.ple_width ** 0.5)
        context = self.per_layer_model_projection(x) * x.size(-1) ** -0.5
        return (tokens.view(shape) + self.per_layer_projection_norm(context.view(shape))) * 2 ** -0.5

    def _lm_head(self, hidden: Tensor) -> Tensor:
        weight = self.embed_tokens.weight if self.tied_lm_head else self.lm_head.weight
        logits = F.linear(hidden, weight)
        cap = self.cfg.get("final_logit_softcapping")
        return (logits / cap).tanh() * cap if cap else logits

    def _prepare_cache(self, cache: KVCache, x: Tensor) -> None:
        """Avoid homogeneous allocation of mixed widths and unused shared slots."""
        if cache.n_layers != self.n_layers:
            raise ValueError(f"KVCache needs {self.n_layers} attention slots")
        if not hasattr(cache, "_grow"):
            return
        required = cache.length + x.size(1)
        first = cache.cache_k[0]
        if first is not None and (cache.window_size or first.size(2) >= required):
            return
        capacity = cache.window_size or max(64, 1 << (required - 1).bit_length())
        for slot, i in enumerate(self.attention_indices):
            layer = self.layers[i]
            if not layer.shared:
                shape = (x.size(0), self.n_kv_heads, capacity, layer.self_attn.dim)
                for buffers in (cache.cache_k, cache.cache_v):
                    buffer = x.new_empty(shape)
                    if cache.length:
                        buffer[:, :, :cache.length] = buffers[slot][:, :, :cache.length]
                    buffers[slot] = buffer

    def forward(
        self, input_ids: Tensor | None = None, *, position_ids: Tensor | None = None,
        cache: KVCache | None = None, keep_last: int | None = None, block_keys: Tensor | None = None,
        return_attn: bool = False, return_qkv: bool = False, return_cache: bool = False,
        return_hidden: bool = False, inputs_embeds: Tensor | None = None,
    ) -> dict[str, Any]:
        """Consume only new tokens. A cache owns all sequence-specific state."""
        started = perf_counter()
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Expected input_ids or inputs_embeds")
            x = self._embed(input_ids)
        else:
            x = inputs_embeds
        b, t, _ = x.shape
        if t == 0:
            raise ValueError("Empty input")
        if cache is None and return_cache:
            cache = KVCache(self.n_layers)
        past = cache.length if cache is not None else 0
        prior = cache.pos if cache is not None and past else None
        if past and (prior is None or prior.shape != (b, past)):
            raise ValueError("Incompatible cache positions; reset the cache")
        if position_ids is None:
            start = prior[:, -1:] + 1 if prior is not None else 0
            position_ids = torch.arange(t, device=x.device).expand(b, t) + start
        elif position_ids.shape != (b, t):
            raise ValueError("position_ids must have shape [B,T]")
        positions = torch.cat((prior, position_ids), 1) if prior is not None else position_ids
        window = cache.window_size if cache is not None else None
        overflow = window is not None and past + t > window
        causal = causal_mask(t, past + t, x.device)[None, None]
        if overflow:
            # Keep the correct rolling history for *each* query of an overflowing chunk.
            columns = torch.arange(past + t, device=x.device)
            causal = causal & (columns[None, :] > columns[past:, None] - window)
        masks = {FULL: causal}
        if LOCAL in self.cfg["layer_types"]:
            cutoff = position_ids[:, :, None] - self.cfg["sliding_window"]
            masks[LOCAL] = causal & (positions[:, None, None, :] > cutoff[:, None])
        angles = {kind: _rope(self.cfg, kind, position_ids) for kind in masks}
        ple = None
        if self.ple_width:
            if input_ids is None:
                raise ValueError("Gemma per-layer embeddings require input_ids")
            ple = self._per_layer(input_ids, x)
        out: dict[str, Any] = {}
        if return_attn:
            out["attn"] = []
        if return_qkv:
            out["qkv"] = []
        if cache is not None:
            self._prepare_cache(cache, x)
        previous = getattr(cache, "hybrid_state", {}) if past else {}
        states: dict[int, Pair] = {}
        latest: dict[str, Pair] = {}
        pending: dict[int, Pair] = {}
        slot = 0
        for i, layer in enumerate(self.layers):
            h = layer.input_layernorm(x)
            kind = layer.kind
            if kind == LINEAR:
                mixed, state = layer.linear_attn(h, previous[i] if past else None)
                if cache is not None:
                    states[i] = state
            else:
                att = layer.self_attn
                if layer.shared:
                    kv = latest[kind]
                else:
                    kv = att.project_kv(h, angles[kind])
                    if cache is not None:
                        if overflow:
                            # append() shifts *all* layers. Defer that shift until
                            # every producer has read its unshifted history.
                            pending[slot] = kv
                            if past:
                                old_k, old_v = cache.get(slot)
                                kv = torch.cat((old_k, kv[0]), 2), torch.cat((old_v, kv[1]), 2)
                        else:
                            kv = cache.append(slot, *kv)
                    latest[kind] = kv
                allowed = masks[kind]
                if block_keys is not None:
                    allowed = _mask_keys(allowed, block_keys, slot, att)
                mixed = att(h, angles[kind], kv, allowed, out)
                slot += 1
            x = layer(x, mixed, None if ple is None else ple[:, :, i])
        if cache is not None:
            if overflow:
                for index, (k, v) in pending.items():
                    cache.append(index, k[:, :, -window:], v[:, :, -window:])
                positions = positions[:, -window:].clone()
            cache.length = positions.size(1)
            cache.pos = positions
            if states:
                setattr(cache, "hybrid_state", states)
            out["cache"] = cache
        x = self.norm(x)
        if return_hidden:
            out["hidden"] = x
        out["logits"] = self._lm_head(x[:, -keep_last:] if keep_last else x)
        LOG.debug("%s B=%d past=%d T=%d logits=%s attention_slots=%d elapsed=%.4fs",
                  self.kind, b, past, t, tuple(out["logits"].shape), slot, perf_counter() - started)
        return out


def _weight_files(model_dir: Path) -> list[Path]:
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        names = set(json.loads(index.read_text())["weight_map"].values())
        if any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
            raise ValueError("Invalid local shard name")
        files = [model_dir / name for name in sorted(names)]
    else:
        files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors in {model_dir}")
    return files


def load_hybrid(model_dir: Path, dtype: torch.dtype) -> tuple[HybridLM, Config]:
    """Load a local text tower on CPU, without allocating a second copy of it."""
    started = perf_counter()
    model_dir = Path(model_dir)
    cfg = _config(json.loads((model_dir / "config.json").read_text()))
    with torch.device("meta"):
        model = HybridLM(cfg)
    expected = model.state_dict()
    weights: dict[str, Tensor] = {}
    for file in _weight_files(model_dir):
        with safe_open(file, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                key = name.removeprefix("model.").removeprefix("language_model.")
                # Ignore non-text towers, MTP and redundant Gemma shared K/V projections.
                if key not in expected:
                    continue
                if key in weights:
                    raise ValueError(f"Duplicate tensor: {name}")
                tensor = shard.get_tensor(name)
                if tensor.shape != expected[key].shape or not tensor.is_floating_point():
                    raise ValueError(f"Invalid tensor {name}: {tensor.shape} {tensor.dtype}, expected {expected[key].shape}")
                # Qwen keeps these two small tensors in FP32 in its BF16 checkpoint.
                fp32 = key.endswith(("linear_attn.A_log", "linear_attn.norm.weight"))
                weights[key] = tensor.to(torch.float32 if fp32 else dtype)
        LOG.debug("%s: %d/%d text tensors loaded", file.name, len(weights), len(expected))
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval()
    LOG.info("Loaded %s: %d blocks, %d attention slots, %s in %.3fs", model.kind,
             len(model.layers), model.n_layers, dtype, perf_counter() - started)
    return model, cfg