"""Local chapter 5 decoders. No Transformers runtime or Hub access.

Based on Sebastian Raschka's LLMs-from-scratch, ch05/{07,11,13,15},
656b1a9b5127056133a8730bd94537b0c52ce320 (Apache-2.0). Changes include
explicit absolute positions, shared KVCache, policy captures and HF tensor names.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .kv_cache import KVCache
from .models_scratch import RMSNorm, ScratchLM, apply_rope, causal_mask, rope_inv_freq

LOG = logging.getLogger(__name__)
Config = dict[str, Any]
Capture = dict[str, list[Any]]
Rotation = tuple[Tensor, Tensor]
FULL, LOCAL = "full_attention", "sliding_attention"


def _layout(layers: int, period: int = 1) -> list[str]:
    return [LOCAL if (i + 1) % period else FULL for i in range(layers)]


def _spec(repo: str, family: str, label: str, params: str, *, width: int, inter: int,
          layers: int, heads: int, kv: int, dim: int, vocab: int, context: int,
          theta: float, en: str, fa: str, tied: bool = False, window: int | None = None,
          **extra: Any) -> Config:
    return dict(
        id=repo, name=repo.split("/")[1], family=family, params=params,
        family_label_en=label, family_label_fa=label, hidden_size=width,
        intermediate_size=inter, num_layers=layers, num_heads=heads, num_kv_heads=kv,
        head_dim=dim, vocab_size=vocab, context_length=context, rope_base=theta,
        rope_local_base=theta if window else None, sliding_window=window,
        query_pre_attn_scalar=None, tie_embeddings=tied, activation="SiLU (SwiGLU)",
        norm="LayerNorm (no bias)" if family == "tiny_aya" else "RMSNorm",
        layer_types=_layout(layers, 4 if window else 1), description_en=en,
        description_fa=fa, **extra,
    )


EXTRA_SPECS: dict[str, Config] = {s["id"]: s for s in (
    _spec("meta-llama/Llama-2-7b-hf", "llama2", "Llama 2 (ch05/07)", "7B",
          width=4096, inter=11008, layers=32, heads=32, kv=32, dim=128, vocab=32000,
          context=4096, theta=10000, en="Multi-head attention, untied output head.",
          fa="مدل Llama 2 با ۳۲ سر توجه و وزن‌های جداگانه برای ورودی و خروجی."),
    _spec("meta-llama/Meta-Llama-3-8B", "llama3", "Llama 3 (ch05/07)", "8B",
          width=4096, inter=14336, layers=32, heads=32, kv=8, dim=128, vocab=128256,
          context=8192, theta=500000, en="Grouped-query attention and unscaled RoPE.",
          fa="مدل Llama 3 با ۸ گروه KV و بدون تغییر مقیاس RoPE."),
    _spec("meta-llama/Llama-3.2-1B", "llama3", "Llama 3.2 (ch05/07)", "1B",
          width=2048, inter=8192, layers=16, heads=32, kv=8, dim=64, vocab=128256,
          context=131072, theta=500000, tied=True, en="Llama 3.2 scaled RoPE and tied embeddings.",
          fa="مدل Llama 3.2 با مقیاس‌بندی فرکانس‌های RoPE و وزن مشترک ورودی و خروجی."),
    *(_spec(f"Qwen/Qwen3-30B-A3B{suffix}", "qwen3_moe", "Qwen3 MoE (ch05/11)", "30B",
            width=2048, inter=6144, layers=48, heads=32, kv=4, dim=128, vocab=151936,
            context=context, theta=1000000, num_experts=128, num_experts_per_tok=8,
            moe_intermediate_size=768, en="Per-head QK norm; 8 of 128 experts per token.",
            fa="مدل Qwen3 برای هر توکن ۸ شبکه از میان ۱۲۸ شبکهٔ متخصص انتخاب می‌کند.")
      for suffix, context in (("-Base", 32768), ("", 40960))),
    _spec("allenai/Olmo-3-1025-7B", "olmo3", "OLMo 3 (ch05/13)", "7B",
          width=4096, inter=11008, layers=32, heads=32, kv=32, dim=128, vocab=100278,
          context=65536, theta=500000, window=4096, en="Post-norm; YaRN only in full attention.",
          fa="مدل OLMo 3 فقط در لایه‌های توجه کامل از YaRN استفاده می‌کند."),
    *(_spec(f"CohereLabs/tiny-aya-{variant}", "tiny_aya", "Tiny Aya (ch05/15)", "3.35B",
            width=2048, inter=11008, layers=36, heads=16, kv=4, dim=128, vocab=262144,
            context=500000, theta=50000, window=4096, tied=True,
            en="Parallel attention and MLP; interleaved RoPE only in local layers.",
            fa="مدل Tiny Aya توجه و شبکهٔ پیش‌خور را موازی محاسبه می‌کند و فقط در لایه‌های محلی از RoPE بهره می‌برد.")
      for variant in ("base", "global")),
)}
EXTRA_MODELS: dict[str, str] = {repo: spec["family"] for repo, spec in EXTRA_SPECS.items()}


def _config(raw: Config) -> Config:
    """Normalize both legacy HF rope_scaling and current per-layer rope_parameters."""
    arch = raw["model_type"]
    if arch not in {"llama", "qwen3_moe", "olmo3", "cohere2"}:
        raise ValueError(f"Unsupported model_type: {arch}")
    if raw.get("quantization_config") or raw.get("hidden_act", "silu") != "silu":
        raise ValueError("Expected unquantized SwiGLU checkpoint")
    n, h, width = raw["num_hidden_layers"], raw["num_attention_heads"], raw["hidden_size"]
    kv = h if raw.get("num_key_value_heads") is None else raw["num_key_value_heads"]
    if min(n, h, kv, width) < 1 or h % kv or (not raw.get("head_dim") and width % h):
        raise ValueError("Invalid layer count or GQA grouping")
    d = raw.get("head_dim") or width // h
    if d % 2 or d < 2:
        raise ValueError("Expected a positive even RoPE dimension")
    hybrid = arch in {"cohere2", "olmo3"}
    window = raw.get("sliding_window", 4096) if hybrid or raw.get("use_sliding_window") else None
    types = raw.get("layer_types")
    if types is None:
        types = _layout(n, raw.get("sliding_window_pattern", 4)) if hybrid else [LOCAL if window else FULL] * n
    if len(types) != n or set(types) - {LOCAL, FULL} or (LOCAL in types and (window or 0) <= 0):
        raise ValueError("Invalid attention layout or missing sliding_window")
    theta = raw.get("rope_theta", 500000.0 if arch == "olmo3" else 10000.0)
    params = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    full = params.get(FULL, params) or {}
    local = params.get(LOCAL, {} if arch == "olmo3" else full) or {}
    ropes = {kind: {"rope_theta": theta, **p} for kind, p in ((FULL, full), (LOCAL, local))}
    experts = raw.get("num_experts", raw.get("num_local_experts", 0))
    family = arch
    if arch == "llama":
        is_third = ropes[FULL]["rope_theta"] >= 500000 or full.get("rope_type") == "llama3"
        family = "llama3" if is_third else "llama2"
    elif arch == "cohere2":
        family = "tiny_aya"
    elif arch == "qwen3_moe":
        if not 0 < raw["num_experts_per_tok"] <= experts or raw.get("decoder_sparse_step", 1) < 1:
            raise ValueError("Invalid sparse routing configuration")
    return dict(
        family=family, vocab_size=raw["vocab_size"], context_length=raw["max_position_embeddings"],
        emb_dim=width, n_heads=h, n_kv_groups=kv, n_layers=n, head_dim=d,
        hidden_dim=raw["intermediate_size"], tie_embeddings=raw.get("tie_word_embeddings", arch == "cohere2"),
        rms_eps=raw.get("layer_norm_eps", 1e-5) if arch == "cohere2" else raw.get("rms_norm_eps", 1e-6),
        layer_types=types, sliding_window=window, rope_base=ropes[FULL]["rope_theta"], ropes=ropes,
        attention_bias=raw.get("attention_bias", False), mlp_bias=raw.get("mlp_bias", False),
        logit_scale=raw.get("logit_scale", 0.0625) if arch == "cohere2" else 1.0,
        num_experts=experts, num_experts_per_tok=raw.get("num_experts_per_tok"),
        moe_hidden_dim=raw.get("moe_intermediate_size"), norm_topk_prob=raw.get("norm_topk_prob", False),
        decoder_sparse_step=raw.get("decoder_sparse_step", 1), mlp_only_layers=raw.get("mlp_only_layers") or [],
    )


def _frequencies(dim: int, p: Config) -> tuple[Tensor, float]:
    """Chapter 5/07 wavelength blending and 5/13 YaRN correction ramp."""
    base = p["rope_theta"]
    inv = rope_inv_freq(dim, base)
    mode = p.get("rope_type", p.get("type", "default"))
    if mode == "default":
        return inv, 1.0
    if mode not in {"llama3", "yarn"}:
        raise ValueError(f"Unsupported RoPE type: {mode}")
    original, factor = p["original_max_position_embeddings"], p["factor"]
    if mode == "llama3":
        low, high = p["low_freq_factor"], p["high_freq_factor"]
        cycles = original / (2 * math.pi / inv)
        mix = ((cycles - low) / (high - low)).clamp(0, 1)
        return (1 - mix) * (inv / factor) + mix * inv, 1.0

    def boundary(rotations: float) -> float:
        return dim * math.log(original / (2 * math.pi * rotations)) / (2 * math.log(base))

    start, end = boundary(p.get("beta_fast", 32)), boundary(p.get("beta_slow", 1))
    if p.get("truncate", True):
        start, end = math.floor(start), math.ceil(end)
    start, end = max(start, 0), min(end, dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - start) / (end - start or 0.001)).clamp(0, 1)
    scale = p.get("attention_factor") or 1 + 0.1 * math.log(factor)
    return inv * (1 - ramp) + (inv / factor) * ramp, scale


class _Norm(nn.Module):
    """OLMo RMSNorm and centered Cohere LayerNorm multiply before casting back."""

    def __init__(self, size: int, eps: float, centered: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps, self.centered = eps, centered

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        if self.centered:
            y = y - y.mean(-1, keepdim=True)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _norm(cfg: Config, size: int) -> nn.Module:
    if cfg["family"] in {"tiny_aya", "olmo3"}:
        return _Norm(size, cfg["rms_eps"], cfg["family"] == "tiny_aya")
    return RMSNorm(size, eps=cfg["rms_eps"])


class _SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(width, hidden, bias=bias)
        self.up_proj = nn.Linear(width, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, width, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MoE(nn.Module):
    """Dispatch only selected token/expert pairs, not all tokens to all experts."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.k, self.renorm = cfg["num_experts_per_tok"], cfg["norm_topk_prob"]
        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False)
        self.experts = nn.ModuleList(_SwiGLU(cfg["emb_dim"], cfg["moe_hidden_dim"])
                                     for _ in range(cfg["num_experts"]))

    def forward(self, x: Tensor) -> Tensor:
        tokens = x.flatten(0, 1)
        weights, ids = self.gate(tokens).float().softmax(-1).topk(self.k, dim=-1)
        if self.renorm:
            weights = weights / weights.sum(-1, keepdim=True)
        weights = weights.to(x.dtype).flatten()
        sorted_ids, order = ids.flatten().sort()
        active, counts = sorted_ids.unique_consecutive(return_counts=True)
        out = torch.zeros_like(tokens)
        for expert, slots in zip(active.tolist(), order.split(counts.tolist())):
            rows = slots // self.k
            values = self.experts[expert](tokens.index_select(0, rows))
            out.index_add_(0, rows, values * weights[slots, None])
        return out.view_as(x)


class _Attention(nn.Module):
    def __init__(self, cfg: Config, index: int) -> None:
        super().__init__()
        self.index, self.family = index, cfg["family"]
        self.dim, self.groups = cfg["head_dim"], cfg["n_heads"] // cfg["n_kv_groups"]
        width, bias = cfg["emb_dim"], cfg["attention_bias"]
        q_size, kv_size = cfg["n_heads"] * self.dim, cfg["n_kv_groups"] * self.dim
        self.q_proj = nn.Linear(width, q_size, bias=bias)
        self.k_proj = nn.Linear(width, kv_size, bias=bias)
        self.v_proj = nn.Linear(width, kv_size, bias=bias)
        self.o_proj = nn.Linear(q_size, width, bias=bias)
        if self.family in {"olmo3", "qwen3_moe"}:
            self.q_norm = _norm(cfg, q_size if self.family == "olmo3" else self.dim)
            self.k_norm = _norm(cfg, kv_size if self.family == "olmo3" else self.dim)

    def _rotate(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        if self.family == "tiny_aya":
            y = x.float()
            rotated = torch.stack((-y[..., 1::2], y[..., ::2]), -1).flatten(-2)
            return (y * cos[:, None] + rotated * sin[:, None]).to(x.dtype)
        if self.family == "olmo3":
            return apply_rope(x.float(), cos, sin).to(x.dtype)
        return apply_rope(x, cos, sin)

    def forward(self, x: Tensor, allowed: Tensor, rotation: Rotation | None,
                cache: KVCache | None, capture: Capture) -> Tensor:
        batch, steps, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if self.family == "olmo3":  # Across the entire projection, not each head.
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (t.view(batch, steps, -1, self.dim).transpose(1, 2) for t in (q, k, v))
        if self.family == "qwen3_moe":
            q, k = self.q_norm(q), self.k_norm(k)
        if rotation is not None:
            q, k = self._rotate(q, *rotation), self._rotate(k, *rotation)
        if cache is not None:
            k, v = cache.append(self.index, k, v)
        if "qkv" in capture:
            capture["qkv"].append((q.detach(), k.detach(), v.detach()))
        if self.groups > 1:
            k, v = k.repeat_interleave(self.groups, 1), v.repeat_interleave(self.groups, 1)
        scores = (q @ k.transpose(-2, -1)) * self.dim ** -0.5
        # A completely evicted row has zero context, not NaNs or uniform leakage.
        scores.masked_fill_(~allowed, torch.finfo(scores.dtype).min)
        probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype).masked_fill(~allowed, 0)
        if "attn" in capture:
            capture["attn"].append(probs.detach())
        return self.o_proj((probs @ v).transpose(1, 2).reshape(batch, steps, -1))


class _Block(nn.Module):
    def __init__(self, cfg: Config, index: int) -> None:
        super().__init__()
        self.family, width = cfg["family"], cfg["emb_dim"]
        self.self_attn = _Attention(cfg, index)
        if self.family != "olmo3":
            self.input_layernorm = _norm(cfg, width)
        if self.family != "tiny_aya":
            self.post_attention_layernorm = _norm(cfg, width)
        if self.family == "olmo3":
            self.post_feedforward_layernorm = _norm(cfg, width)
        sparse = (self.family == "qwen3_moe" and index not in cfg["mlp_only_layers"]
                  and (index + 1) % cfg["decoder_sparse_step"] == 0)
        self.mlp = _MoE(cfg) if sparse else _SwiGLU(width, cfg["hidden_dim"], cfg["mlp_bias"])

    def forward(self, x: Tensor, allowed: Tensor, rotation: Rotation | None,
                cache: KVCache | None, capture: Capture) -> Tensor:
        h = x if self.family == "olmo3" else self.input_layernorm(x)
        attn = self.self_attn(h, allowed, rotation, cache, capture)
        if self.family == "tiny_aya":
            return x + attn + self.mlp(h)
        if self.family == "olmo3":
            x = x + self.post_attention_layernorm(attn)
            return x + self.post_feedforward_layernorm(self.mlp(x))
        x = x + attn
        return x + self.mlp(self.post_attention_layernorm(x))


class ExtraLM(ScratchLM):
    """Chapter 5 models sharing a single absolute-position cache and capture path."""

    def __init__(self, cfg: Config, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.cfg, self.dtype, self.kind = cfg, dtype, cfg["family"]
        self.n_layers, self.n_heads = cfg["n_layers"], cfg["n_heads"]
        self.head_dim, self.n_kv_heads = cfg["head_dim"], cfg["n_kv_groups"]
        self.vocab_size, self.context_length = cfg["vocab_size"], cfg["context_length"]
        self.tied_lm_head, self.sliding_window = cfg["tie_embeddings"], cfg["sliding_window"]
        self.embed_tokens = nn.Embedding(self.vocab_size, cfg["emb_dim"])
        self.layers = nn.ModuleList(_Block(cfg, i) for i in range(self.n_layers))
        self.final_norm = _norm(cfg, cfg["emb_dim"])
        self.lm_head = nn.Linear(cfg["emb_dim"], self.vocab_size, bias=False)
        if self.tied_lm_head:
            self.lm_head.weight = self.embed_tokens.weight
        self.to(dtype=dtype)
        self.scales: dict[str, float] = {}
        for kind in set(cfg["layer_types"]):
            if self.kind == "tiny_aya" and kind == FULL:
                continue
            # Keep float32 frequencies real even when weights start on meta.
            with torch.device("cpu"):
                inv, self.scales[kind] = _frequencies(self.head_dim, cfg["ropes"][kind])
            self.register_buffer(f"inv_{kind}", inv, persistent=False)

    def _embed(self, ids: Tensor) -> Tensor:
        return self.embed_tokens(ids)

    def _lm_head(self, hidden: Tensor) -> Tensor:
        logits = self.lm_head(hidden)
        return logits if self.cfg["logit_scale"] == 1 else logits * self.cfg["logit_scale"]

    def forward(self, input_ids: Tensor | None = None, *, cache: KVCache | None = None,
                position_ids: Tensor | None = None, return_cache: bool = False,
                **kwargs: Any) -> dict[str, Any]:
        """Keep the cache request-local; a compacted cache length is not a RoPE offset."""
        if cache is None and return_cache:
            cache = KVCache(self.n_layers)
        if cache is not None and cache.length and cache.pos is not None and position_ids is None:
            tokens = input_ids if input_ids is not None else kwargs.get("inputs_embeds")
            if tokens is not None:
                offsets = torch.arange(1, tokens.size(1) + 1, device=tokens.device)
                position_ids = cache.pos[:, -1:] + offsets
        out = super().forward(input_ids, cache=cache, position_ids=position_ids,
                              return_cache=return_cache, **kwargs)
        if cache is not None:
            out["cache"] = cache
        return out

    def _rotation(self, positions: Tensor, kind: str) -> Rotation | None:
        if kind not in self.scales:
            return None  # Tiny Aya full attention uses no positional rotation.
        inv = getattr(self, f"inv_{kind}")
        if inv.dtype != torch.float32:
            # A later model.to(dtype=...) may have rounded the RoPE frequencies.
            inv, _ = _frequencies(self.head_dim, self.cfg["ropes"][kind])
            inv = inv.to(positions.device)
            setattr(self, f"inv_{kind}", inv)
        angles = positions.float()[..., None] * inv
        angles = angles.repeat_interleave(2, -1) if self.kind == "tiny_aya" else torch.cat((angles, angles), -1)
        return angles.cos() * self.scales[kind], angles.sin() * self.scales[kind]

    def _allowed(self, base: Tensor, block: Tensor | None, index: int) -> Tensor:
        if block is None:
            return base
        if block.ndim == 4:
            block = block[index]
        if block.ndim == 2:
            block = block[:, None, :]
        if (block.dtype != torch.bool or block.ndim != 3 or block.shape[-1] != base.shape[-1]
            or block.shape[1] not in {1, self.n_kv_heads, self.n_heads}):
            raise ValueError("Expected block_keys [B,K], [B,Hkv,K] or [L,B,Hkv,K]")
        if block.shape[1] == self.n_kv_heads and self.n_heads != self.n_kv_heads:
            block = block.repeat_interleave(self.n_heads // self.n_kv_heads, 1)
        return base & ~block[:, :, None, :]

    def _run_blocks(self, x: Tensor, position_ids: Tensor, cache: KVCache | None,
                    block_keys: Tensor | None, capture: Capture, use_cache: bool) -> Tensor:
        batch, steps, _ = x.shape
        past = cache.length if cache is not None else 0
        pos = position_ids.expand(batch, steps)
        all_pos = pos
        if cache is not None:
            if cache.window_size is not None:
                if steps > cache.window_size:
                    raise ValueError("Chunk exceeds KVCache window_size")
                past = min(past, cache.window_size - steps)
            if past:
                if cache.pos is None:
                    raise ValueError("Missing absolute positions in non-empty cache")
                all_pos = torch.cat((cache.pos[:, -past:], pos), dim=1)
        base = causal_mask(steps, past + steps, x.device)[None, None]
        masks = {FULL: base}
        if LOCAL in self.cfg["layer_types"]:
            oldest = pos[:, None, :, None] - self.sliding_window
            masks[LOCAL] = base & (all_pos[:, None, None, :] > oldest)
        rotations = {kind: self._rotation(pos, kind) for kind in set(self.cfg["layer_types"])}
        for i, layer in enumerate(self.layers):
            kind = self.cfg["layer_types"][i]
            allowed = self._allowed(masks[kind], block_keys, i)
            x = layer(x, allowed, rotations[kind], cache, capture)
        if cache is not None:
            cache.length, cache.pos = past + steps, all_pos
        LOG.debug("%s batch=%d new=%d past=%d total=%d capture=%s cache=%s",
                  self.kind, batch, steps, past, past + steps, tuple(capture), use_cache)
        return x


def _weights(root: Path) -> Iterator[tuple[str, Tensor]]:
    """Open only local checkpoint shards. Unpack Transformers 5 fused expert views."""
    index = root / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
            raise ValueError("Expected local safetensors shard names")
        files = [root / name for name in shards]
    else:
        files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors in {root}")
    for file in files:
        LOG.debug("Reading %s", file)
        with safe_open(file, framework="pt", device="cpu") as src:
            for key in src.keys():
                if key.endswith(".rotary_emb.inv_freq"):
                    continue  # Older Llama snapshots persist this derived buffer.
                tensor = src.get_tensor(key)
                if key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                    prefix, proj = key.rsplit(".", 1)
                    names = ("gate_proj", "up_proj") if proj == "gate_up_proj" else (proj,)
                    for i, expert in enumerate(tensor.unbind()):
                        for name, weight in zip(names, expert.chunk(len(names)), strict=True):
                            yield f"{prefix}.{i}.{name}.weight", weight
                else:
                    yield key, tensor


def load_extra(model_dir: Path, dtype: torch.dtype) -> tuple[ExtraLM, Config]:
    """Load a local HF directory without allocating a second initialized model."""
    start = perf_counter()
    cfg = _config(json.loads((model_dir / "config.json").read_text()))
    with torch.device("meta"):
        model = ExtraLM(cfg, dtype)
    state: dict[str, Tensor] = {}
    for name, tensor in _weights(model_dir):
        key = name.removeprefix("model.")
        if key == "norm.weight":
            key = "final_norm.weight"
        if key in state or not tensor.is_floating_point():
            raise ValueError(f"Duplicate or non-floating weight: {name}")
        state[key] = tensor.to(dtype=dtype)
    if model.tied_lm_head:
        emb = state.get("embed_tokens.weight", state.get("lm_head.weight"))
        if emb is None or ("lm_head.weight" in state and not torch.equal(emb, state["lm_head.weight"])):
            raise ValueError("Missing or inconsistent tied embeddings")
        state["embed_tokens.weight"] = state["lm_head.weight"] = emb
    model.load_state_dict(state, strict=True, assign=True)
    if model.tied_lm_head:
        model.lm_head.weight = model.embed_tokens.weight
    LOG.info("Loaded %s (%s, %d layers) in %.3fs", model.kind, dtype, model.n_layers, perf_counter() - start)
    return model.eval(), cfg