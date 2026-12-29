"""Curated model registry + method-family metadata.

Model specs are verified against the cached HuggingFace `config.json` files of
the clean-room models (Qwen3 / Gemma3).  Only models supported by the
rasbt-style scratch implementations in `app.engine` are listed here.
"""
from __future__ import annotations

from typing import Any

from .engine.extra_models import EXTRA_SPECS
from .engine.hybrid_models import HYBRID_SPECS


def _gemma_layers(n_layers: int, pattern: int = 6) -> list[str]:
    return [
        "full_attention" if (i % pattern == pattern - 1) else "sliding_attention"
        for i in range(n_layers)
    ]


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3-0.6B": {
        "id": "Qwen/Qwen3-0.6B",
        "name": "Qwen3-0.6B",
        "family": "qwen3",
        "family_label_en": "Qwen3 (reasoning-from-scratch chC/chD)",
        "family_label_fa": "Qwen3 (کدهای chC/chD)",
        "params": "0.6B",
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_layers": 28,
        "num_heads": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "context_length": 40960,
        "rope_base": 1_000_000.0,
        "rope_local_base": None,
        "sliding_window": None,
        "query_pre_attn_scalar": None,
        "tie_embeddings": True,
        "norm": "RMSNorm",
        "activation": "SiLU (SwiGLU)",
        "layer_types": ["full_attention"] * 28,
        "description_en": "Small dense Qwen3 model with QK-norm, RoPE (theta=1e6), GQA 16/8 and tied embeddings.",
        "description_fa": "مدل متراکم کوچک Qwen3 با QK-norm، RoPE (تتا=۱۰⁶)، GQA با نسبت ۱۶/۸ و embedding مشترک.",
    },
    "Qwen/Qwen3-1.7B": {
        "id": "Qwen/Qwen3-1.7B",
        "name": "Qwen3-1.7B",
        "family": "qwen3",
        "family_label_en": "Qwen3 (reasoning-from-scratch chC/chD)",
        "family_label_fa": "Qwen3 (کدهای chC/chD)",
        "params": "1.7B",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_layers": 28,
        "num_heads": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "context_length": 40960,
        "rope_base": 1_000_000.0,
        "rope_local_base": None,
        "sliding_window": None,
        "query_pre_attn_scalar": None,
        "tie_embeddings": True,
        "norm": "RMSNorm",
        "activation": "SiLU (SwiGLU)",
        "layer_types": ["full_attention"] * 28,
        "description_en": "Dense Qwen3 model (same layer geometry as 0.6B, wider hidden 2048).",
        "description_fa": "مدل متراکم Qwen3 با هندسهٔ لایهٔ مشابه ۰٫۶B و عرض مخفی ۲۰۴۸.",
    },
    "google/gemma-3-270m": {
        "id": "google/gemma-3-270m",
        "name": "Gemma3-270M",
        "family": "gemma3",
        "family_label_en": "Gemma3 (LLMs-from-scratch ch05/12)",
        "family_label_fa": "Gemma3 (کدهای ch05/12)",
        "params": "270M",
        "hidden_size": 640,
        "intermediate_size": 2048,
        "num_layers": 18,
        "num_heads": 4,
        "num_kv_heads": 1,
        "head_dim": 256,
        "vocab_size": 262144,
        "context_length": 32768,
        "rope_base": 1_000_000.0,
        "rope_local_base": 10_000.0,
        "sliding_window": 512,
        "query_pre_attn_scalar": 256,
        "tie_embeddings": True,
        "norm": "RMSNorm (1+w, Gemma style)",
        "activation": "GeGLU (tanh)",
        "layer_types": _gemma_layers(18),
        "description_en": "Gemma3 with local/global RoPE, 5:1 sliding/full attention (window 512), MQA (4 query / 1 KV head), embedding scale sqrt(d).",
        "description_fa": "Gemma3 با RoPE محلی/جهانی، توجه لغزان/کامل ۵:۱ (پنجرهٔ ۵۱۲)، MQA (۴ سر پرسش به ۱ سر KV) و مقیاس embedding برابر √d.",
    },
    "google/gemma-3-1b-pt": {
        "id": "google/gemma-3-1b-pt",
        "name": "Gemma3-1B-pt",
        "family": "gemma3",
        "family_label_en": "Gemma3 (LLMs-from-scratch ch05/12)",
        "family_label_fa": "Gemma3 (کدهای ch05/12)",
        "params": "1B",
        "hidden_size": 1152,
        "intermediate_size": 6912,
        "num_layers": 26,
        "num_heads": 4,
        "num_kv_heads": 1,
        "head_dim": 256,
        "vocab_size": 262144,
        "context_length": 32768,
        "rope_base": 1_000_000.0,
        "rope_local_base": 10_000.0,
        "sliding_window": 512,
        "query_pre_attn_scalar": 256,
        "tie_embeddings": True,
        "norm": "RMSNorm (1+w, Gemma style)",
        "activation": "GeGLU (tanh)",
        "layer_types": _gemma_layers(26),
        "description_en": "Gemma3 1B pretrained: 26 layers, MQA, hybrid sliding/full attention, tied embeddings.",
        "description_fa": "Gemma3 یک‌میلیاردی پیش‌آموزش‌دیده: ۲۶ لایه، MQA، توجه ترکیبی لغزان/کامل و embedding مشترک.",
    },
}

for _suffix, _context in (("-Base", 32768), ("", 40960)):
    _name = f"Qwen3-4B{_suffix}"
    MODEL_SPECS[f"Qwen/{_name}"] = {
        **MODEL_SPECS["Qwen/Qwen3-0.6B"], "id": f"Qwen/{_name}", "name": _name,
        "params": "4B", "hidden_size": 2560, "intermediate_size": 9728,
        "num_layers": 36, "num_heads": 32, "context_length": _context,
        "layer_types": ["full_attention"] * 36,
        "description_en": "Dense Qwen3, 36 layers, GQA 32/8 (appendix D).",
        "description_fa": "مدل متراکم پیوست D با ۳۶ لایه، ۳۲ سر پرسش و ۸ سر کلید و مقدار.",
    }
MODEL_SPECS.update(EXTRA_SPECS)
MODEL_SPECS.update(HYBRID_SPECS)
DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"


def estimate_params(spec: dict[str, Any]) -> int:
    """Analytic parameter count (matches the scratch model structure, tied LM head)."""
    emb = int(spec["hidden_size"])
    inter = int(spec["intermediate_size"])
    layers = int(spec["num_layers"])
    nh = int(spec["num_heads"])
    nkv = int(spec["num_kv_heads"])
    hd = int(spec["head_dim"])
    vocab = int(spec["vocab_size"])
    q_dim = nh * hd
    kv_dim = nkv * hd
    family = spec["family"]
    norms = (4 if family == "gemma3" else 1 if family == "tiny_aya" else 2) * emb
    if family in {"qwen3", "gemma3", "qwen3_moe"}:
        norms += 2 * hd
    elif family == "olmo3":
        norms += q_dim + kv_dim
    ffn = 3 * emb * inter
    if family == "qwen3_moe":
        ffn = spec["num_experts"] * emb * (3 * spec["moe_intermediate_size"] + 1)
    per_layer = 2 * emb * (q_dim + kv_dim) + norms + ffn
    total = vocab * emb * (1 if spec["tie_embeddings"] else 2) + layers * per_layer + emb
    return int(total)


def spec_public(spec: dict[str, Any], cached: bool, loaded: bool) -> dict[str, Any]:
    out = dict(spec)
    out["kv_ratio"] = round(spec["num_kv_heads"] / max(1, spec["num_heads"]), 4)
    out["group_size"] = max(1, spec["num_heads"] // max(1, spec["num_kv_heads"]))
    out["params_num"] = spec.get("params_num") or estimate_params(spec)
    out["cached"] = cached
    out["loaded"] = loaded
    return out


# --------------------------------------------------------------------- method families
# The 25 policies of the thesis grouped by mechanism (chapter 2.2 / table 6.2).
METHOD_GROUPS: dict[str, dict[str, Any]] = {
    "position": {
        "label_fa": "فقط جایگاه",
        "label_en": "Position only",
        "color": "#38bdf8",
    },
    "accumulated_attention": {
        "label_fa": "جمع توجه گذشته",
        "label_en": "Accumulated attention",
        "color": "#6366f1",
    },
    "recent_to_rest": {
        "label_fa": "توجه چند توکن آخر",
        "label_en": "Observation-window attention",
        "color": "#8b5cf6",
    },
    "future_attention": {
        "label_fa": "تخمین توجه آینده",
        "label_en": "Future-attention estimate",
        "color": "#d946ef",
    },
    "head_budget": {
        "label_fa": "سهم هر سر توجه",
        "label_en": "Head-level budget",
        "color": "#f59e0b",
    },
    "precision_dimension": {
        "label_fa": "کاهش دقت یا بُعد (نماینده)",
        "label_en": "Precision/dimension (proxy)",
        "color": "#f43f5e",
    },
    "baseline": {
        "label_fa": "قاعدهٔ ساده و مرجع",
        "label_en": "Simple baseline / reference",
        "color": "#10b981",
    },
    "team": {
        "label_fa": "درون‌تیمی",
        "label_en": "In-team proposal",
        "color": "#94a3b8",
    },
}

METHOD_TO_GROUP: dict[str, str] = {
    "streaming_llm": "position",
    "h2o": "accumulated_attention",
    "duet": "accumulated_attention",
    "rdkv": "accumulated_attention",
    "snapkv": "recent_to_rest",
    "adakv": "recent_to_rest",
    "pyramidkv": "recent_to_rest",
    "sparq": "recent_to_rest",
    "quest": "recent_to_rest",
    "rocketkv": "recent_to_rest",
    "specattn": "recent_to_rest",
    "foresightkv": "future_attention",
    "kvpop": "future_attention",
    "kvzip": "future_attention",
    "lukv": "future_attention",
    "duo_attention": "head_budget",
    "fastgen": "head_budget",
    "kivi": "precision_dimension",
    "kvquant": "precision_dimension",
    "palu": "precision_dimension",
    "random": "baseline",
    "first_k": "baseline",
    "last_k": "baseline",
    "full_kv": "baseline",
    "mmr_greedy": "team",
}

METHOD_LABELS_FA: dict[str, str] = {
    "streaming_llm": "StreamingLLM (چهار توکن آغازین + پنجرهٔ اخیر)",
    "h2o": "H2O (جمع توجه دریافتی)",
    "duet": "Duet (جمع توجه گذشته)",
    "rdkv": "RDKV (جمع توجه گذشته)",
    "snapkv": "SnapKV (رأی پنجرهٔ مشاهده)",
    "adakv": "AdaKV (سهمیهٔ سرها)",
    "pyramidkv": "PyramidKV (سهمیهٔ هرمی لایه‌ها)",
    "sparq": "SparQ (تُنُک‌سازی پرسش)",
    "quest": "Quest (بیشینهٔ QK در صفحه‌ها)",
    "rocketkv": "RocketKV (نمایندهٔ پنجره/توجه)",
    "specattn": "SpecAttn (لایهٔ پیش‌نویس)",
    "foresightkv": "ForesightKV (پیش‌بینی توجه آینده)",
    "kvpop": "KVPop (پیش‌بینی اهمیت آینده)",
    "kvzip": "KVzip (بازسازی/فشرده‌سازی KV)",
    "lukv": "LukV (تخمین توجه آینده)",
    "duo_attention": "DuoAttention (سرهای بازیابی/جریانی)",
    "fastgen": "FastGen (طبقه‌بندی سرها)",
    "kivi": "Kivi (کوانتیزاسیون KV)",
    "kvquant": "KVQuant (کوانتیزاسیون KV)",
    "palu": "Palu (فشرده‌سازی بُعد KV)",
    "random": "Random (تصادفی + سینک)",
    "first_k": "First-k (توکن‌های آغازین)",
    "last_k": "Last-k (توکن‌های پایانی)",
    "full_kv": "Full-KV (مرجع بدون حذف)",
    "mmr_greedy": "MMR Greedy (پیشنهاد درون‌تیمی)",
}
