"""آزمون‌های گونه‌های GPT فصل چهارم (بدون نیاز به وزن یا شبکه)."""
from __future__ import annotations

import pytest
import torch

from app.engine.gpt_variants import (
    BASE_CONFIG, VARIANT_NAMES, VARIANT_SPECS, GPTVariantModel, build_family,
    build_variant, kv_cache_bytes, share_weights,
)
from app.engine.kv_cache import KVCache

CFG = {
    **BASE_CONFIG,
    "vocab_size": 64,
    "context_length": 32,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "hidden_dim": 64,
    "n_kv_groups": 2,
    "latent_dim": 8,
    "sliding_window_size": 4,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "index_n_heads": 4,
    "index_head_dim": 8,
    "topk": 3,
    "n_kv_producing_layers": 1,
}

IDS = torch.tensor([[1, 7, 3, 11, 5, 9, 2, 13]])


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_forward_shape_and_finite(variant: str) -> None:
    model = build_variant(variant, CFG, seed=7)
    with torch.no_grad():
        out = model(IDS)["logits"]
    assert out.shape == (1, IDS.shape[1], CFG["vocab_size"])
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_cache_parity(variant: str) -> None:
    """خروجی مسیر با حافظه باید با مسیر بی‌حافظه یکی باشد."""
    model = build_variant(variant, CFG, seed=7)
    with torch.no_grad():
        full = model(IDS)["logits"]
        cache = KVCache(model.n_layers)
        rows = [model(IDS[:, :5], cache=cache)["logits"]]
        for i in range(5, IDS.shape[1]):
            rows.append(model(IDS[:, i:i + 1], cache=cache)["logits"])
        cached = torch.cat(rows, dim=1)
    assert torch.allclose(full, cached, atol=1e-4)


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_deterministic(variant: str) -> None:
    model = build_variant(variant, CFG, seed=7)
    with torch.no_grad():
        a = model(IDS)["logits"]
        b = model(IDS)["logits"]
    assert torch.equal(a, b)


def test_family_shares_base_weights() -> None:
    """همهٔ گونه‌ها باید وزن‌های پایهٔ یکسان داشته باشند."""
    family = build_family(CFG, seed=11)
    base = family["mha"]
    for name, model in family.items():
        assert torch.equal(model.wte.weight, base.wte.weight), name
        assert torch.equal(model.wpe.weight, base.wpe.weight), name
        assert torch.equal(model.ln_f.weight, base.ln_f.weight), name


def test_ffn_matches_mha() -> None:
    """گونهٔ ffn همان مدل پایه است و باید دقیقاً همان خروجی را بدهد."""
    family = build_family(CFG, seed=11)
    with torch.no_grad():
        a = family["mha"](IDS)["logits"]
        b = family["ffn"](IDS)["logits"]
    assert torch.allclose(a, b, atol=1e-6)


def test_gqa_cache_is_smaller() -> None:
    family = build_family(CFG, seed=11)
    assert kv_cache_bytes(family["gqa"], 1) < kv_cache_bytes(family["mha"], 1)
    assert kv_cache_bytes(family["mla"], 1) < kv_cache_bytes(family["gqa"], 1)
    assert kv_cache_bytes(family["kv_sharing"], 1) < kv_cache_bytes(family["mha"], 1)


def test_swa_window_limits_attention() -> None:
    """در SWA هر پرسش فقط به توکن‌های داخل پنجره نگاه می‌کند."""
    model = build_variant("swa", CFG, seed=7)
    with torch.no_grad():
        out = model(IDS, return_attn=True)
    attn = out["attn"][0][0]  # [H, T, T]
    window = CFG["sliding_window_size"]
    for i in range(IDS.shape[1]):
        for j in range(IDS.shape[1]):
            if i - j >= window:
                assert attn[:, i, j].abs().max() < 1e-6


def test_dsa_keeps_at_most_topk() -> None:
    """در DSA هر پرسش حداکثر به topk توکن توجه می‌کند."""
    model = build_variant("dsa", CFG, seed=7)
    with torch.no_grad():
        out = model(IDS, return_attn=True)
    attn = out["attn"][0][0]
    nonzero = (attn > 0).sum(dim=-1)
    assert int(nonzero.max()) <= CFG["topk"]


def test_kv_sharing_reuses_layer_zero() -> None:
    """لایه‌های بعدی باید همان کلید و مقدار لایهٔ اول را ببینند."""
    model = build_variant("kv_sharing", CFG, seed=7)
    with torch.no_grad():
        out = model(IDS, return_qkv=True)
    _q0, k0, v0 = out["qkv"][0]
    _q1, k1, v1 = out["qkv"][1]
    assert torch.equal(k0, k1)
    assert torch.equal(v0, v1)


def test_mla_cache_holds_latent() -> None:
    """حافظهٔ MLA باید بردار نهفته را نگه دارد، نه کلید و مقدار کامل."""
    model = build_variant("mla", CFG, seed=7)
    cache = KVCache(model.n_layers)
    with torch.no_grad():
        model(IDS, cache=cache)
    assert cache.cache_k[0].shape[1] == 1
    assert cache.cache_k[0].shape[3] == CFG["latent_dim"]


def test_block_keys_mask_positions() -> None:
    """مسدود کردن یک موقعیت باید اثرش را در خروجی نشان دهد."""
    model = build_variant("mha", CFG, seed=7)
    block = torch.zeros(1, IDS.shape[1], dtype=torch.bool)
    block[0, 2] = True
    with torch.no_grad():
        base = model(IDS)["logits"]
        masked = model(IDS, block_keys=block)["logits"]
    assert not torch.allclose(base, masked)


def test_unknown_variant_rejected() -> None:
    with pytest.raises(ValueError):
        GPTVariantModel(CFG, variant="nope")


def test_specs_cover_all_variants() -> None:
    assert set(VARIANT_SPECS) == set(VARIANT_NAMES)
    for name, spec in VARIANT_SPECS.items():
        assert spec["source"].startswith("ch04/")
        assert spec["description_fa"]
