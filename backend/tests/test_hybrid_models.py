"""CPU-only hybrid decoder checks. No Hub access or pretrained test dependency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from app.engine.hybrid_models import FULL, LINEAR, LOCAL, HYBRID_SPECS, HybridLM, _config, load_hybrid
from app.engine.kv_cache import KVCache
from app.engine.methods import capture_layers
from app.registry import MODEL_SPECS

IDS = torch.tensor([[2, 4, 17, 7, 9, 1, 11], [13, 5, 6, 8, 2, 10, 12]])
POS = torch.tensor([[0, 1, 5, 6, 7, 12, 13], [3, 5, 6, 7, 9, 10, 11]])


def _tiny(qwen: bool) -> dict[str, Any]:
    c: dict[str, Any] = dict(
        vocab_size=64, hidden_size=32, intermediate_size=48, head_dim=8,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=4,
        layer_types=[LINEAR if qwen else LOCAL, FULL] * 2, rms_norm_eps=1e-6,
        max_position_embeddings=128, tie_word_embeddings=True,
    )
    if qwen:
        c.update(model_type="qwen3_5_text", linear_num_key_heads=2, linear_num_value_heads=4,
                 linear_key_head_dim=8, linear_value_head_dim=6, linear_conv_kernel_dim=4,
                 rope_parameters=dict(rope_type="default", rope_theta=1e7,
                                      partial_rotary_factor=0.5, mrope_section=[1, 1, 0]))
    else:
        c.update(model_type="gemma4_text", sliding_window=4, global_head_dim=16,
                 hidden_size_per_layer_input=8, vocab_size_per_layer_input=64,
                 num_kv_shared_layers=2, final_logit_softcapping=3.0,
                 rope_parameters={LOCAL: dict(rope_type="default", rope_theta=1e4),
                                  FULL: dict(rope_type="proportional", rope_theta=1e6,
                                             partial_rotary_factor=0.25)})
    return c


@pytest.fixture(params=[True, False], ids=["qwen3.5", "gemma4"])
def model(request: pytest.FixtureRequest) -> HybridLM:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        return HybridLM(_config(_tiny(request.param))).eval()


def _close(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_registry_specs() -> None:
    assert set(HYBRID_SPECS) == {"Qwen/Qwen3.5-2B", "google/gemma-4-E4B-it"}
    for repo, spec in HYBRID_SPECS.items():
        assert spec.keys() >= MODEL_SPECS["Qwen/Qwen3-0.6B"].keys()
        assert repo == spec["id"] and len(spec["layer_types"]) == spec["num_layers"]
        assert sum(kind != LINEAR for kind in spec["layer_types"]) == spec["num_attention_layers"]


@pytest.mark.parametrize("qwen", [True, False], ids=["qwen3.5", "gemma4"])
@torch.no_grad()
def test_hf_checkpoint_parity(tmp_path: Path, qwen: bool) -> None:
    """Use independent HF weights, eager probabilities and logits, not scratch round trips."""
    hf = pytest.importorskip("transformers", minversion="5.20.2")
    cfg = _tiny(qwen)
    config_cls = hf.Qwen3_5TextConfig if qwen else hf.Gemma4TextConfig
    lm_cls = hf.Qwen3_5ForCausalLM if qwen else hf.Gemma4ForCausalLM
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(33)
        reference = lm_cls(config_cls(**cfg, attn_implementation="eager")).eval()
        # Exercise nontrivial norm multipliers, scalar buffers and output softcap.
        for name, value in reference.state_dict().items():
            if name.endswith("layer_scalar"):
                value.fill_(0.85)
            elif name.endswith("norm.weight"):
                value.add_(torch.randn_like(value) * 0.1)
    weights = {k.replace("model.", "model.language_model.", 1): v.contiguous()
               for k, v in reference.state_dict().items() if k != "lm_head.weight"}
    weights["model.visual.unused"] = torch.zeros(1)
    if not qwen:
        weights["model.language_model.layers.2.self_attn.k_proj.weight"] = torch.randn(16, 32)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": reference.config.to_dict()}))
    mapping = {}
    for i in range(2):
        filename = f"model-{i}.safetensors"
        part = dict(list(weights.items())[i::2])
        save_file(part, str(tmp_path / filename))
        mapping.update(dict.fromkeys(part, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    scratch, c = load_hybrid(tmp_path, torch.float32)
    assert c["n_layers"] == 4 and not scratch.training
    assert scratch.attention_indices == ((1, 3) if qwen else (0, 1, 2, 3))
    expected = reference(IDS, use_cache=False, output_attentions=True, output_hidden_states=True)
    actual = scratch(IDS, return_attn=True, return_hidden=True, return_qkv=True)
    _close(actual["logits"], expected.logits)
    _close(actual["hidden"], expected.hidden_states[-1])
    assert len(actual["attn"]) == len(expected.attentions) == scratch.n_layers
    for a, e in zip(actual["attn"], expected.attentions, strict=True):
        _close(a, e)
    # HF normally computes locality from column indices. For the deletion
    # experiment, explicitly give it the same absolute-position visibility.
    distance = POS[:, None, :, None] - POS[:, None, None, :]
    causal = torch.zeros_like(distance, dtype=torch.float32).masked_fill(distance < 0, -torch.inf)
    masks = {FULL: causal, LINEAR: None, LOCAL: causal.masked_fill(distance >= 4, -torch.inf)}
    gapped = reference(IDS, position_ids=POS, attention_mask=masks, use_cache=False)
    _close(scratch(IDS, position_ids=POS)["logits"], gapped.logits)
    cache = KVCache(scratch.n_layers, window_size=9)
    for start, stop in ((0, 2), (2, 6), (6, 7)):
        chunk = scratch(IDS[:, start:stop], cache=cache)
        _close(chunk["logits"], expected.logits[:, start:stop])
    assert not any(t.is_meta for t in scratch.state_dict().values())


@torch.no_grad()
def test_gapped_cache_reset_and_isolation(model: HybridLM) -> None:
    full = model(IDS, position_ids=POS, return_qkv=True, return_attn=True)
    cache = KVCache(model.n_layers, window_size=8)
    first = model(IDS[:, :2], position_ids=POS[:, :2], cache=cache, keep_last=1)
    assert first["cache"] is cache and cache.length == 2
    _close(first["logits"], full["logits"][:, 1:2])
    ptr = cache.get(0)[0].data_ptr()
    other = model(IDS[:1, :3], return_cache=True)["cache"]
    assert other is not cache
    mid = model(IDS[:, 2:6], position_ids=POS[:, 2:6], cache=cache)
    _close(mid["logits"], full["logits"][:, 2:6])
    end = model(IDS[:, 6:], cache=cache, return_qkv=True, return_attn=True)
    _close(end["logits"], full["logits"][:, -1:])
    assert cache.length == 7 and torch.equal(cache.pos, POS) and cache.get(0)[0].data_ptr() == ptr
    for i, (q, k, v) in enumerate(end["qkv"]):
        fq, fk, fv = full["qkv"][i]
        _close(q, fq[:, :, -1:])
        _close(k, fk)
        _close(v, fv)
        _close(end["attn"][i], full["attn"][i][:, :, -1:])
    cache.reset()
    _close(model(IDS[:, :3], cache=cache)["logits"], model(IDS[:, :3])["logits"])


@torch.no_grad()
def test_cache_compaction_keeps_recurrent_history(model: HybridLM) -> None:
    cache = KVCache(model.n_layers, window_size=8)
    model(IDS[:, :5], cache=cache, position_ids=POS[:, :5])
    keep = torch.tensor([0, 2, 4])
    cache.keep_columns(keep)
    actual = model(IDS[:, 5:], position_ids=POS[:, 5:], cache=cache, return_attn=True)
    # Evict only for new queries: past state (including the linear recurrence)
    # must still be that of the complete prefix.
    assert torch.equal(cache.pos, POS[:, [0, 2, 4, 5, 6]])
    for i, attn in enumerate(actual["attn"]):
        assert attn.shape == (2, 4, 2, 5)
        assert not attn[:, :, 0, -1].any()
        if model.kind == "gemma4" and i % 2 == 0:
            assert not attn[0, :, 0, :3].any()
    if model.kind == "qwen3.5":
        assert set(cache.hybrid_state) == {0, 2}
        history, recurrent = cache.hybrid_state[0]
        assert history.size(-1) == 3 and recurrent.shape == (2, 4, 8, 6)
        assert recurrent.dtype == torch.float32
        complete = model(IDS, position_ids=POS, return_cache=True)["cache"]
        _close(recurrent, complete.hybrid_state[0][1])


@torch.no_grad()
def test_real_captures_and_masks(model: HybridLM) -> None:
    out = model(IDS, position_ids=POS, return_attn=True, return_qkv=True)
    assert len(capture_layers(model, IDS[:1])) == len(out["qkv"]) == model.n_layers
    assert model.n_layers == (2 if model.kind == "qwen3.5" else 4)
    for i, (q, k, v) in enumerate(out["qkv"]):
        assert q.size(1) == 4 and k.size(1) == 2 and k.shape == v.shape
        scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2)
        allowed = torch.ones_like(scores, dtype=torch.bool).tril()
        if model.kind == "qwen3.5":
            scores *= q.size(-1) ** -0.5
        else:
            assert q.size(-1) == (8 if i % 2 == 0 else 16)
            if i % 2 == 0:
                allowed &= (POS[:, :, None] - POS[:, None, :])[:, None] < 4
            if i >= 2:
                _close(k, out["qkv"][i - 2][1])
                _close(v, out["qkv"][i - 2][2])
        _close(scores.masked_fill(~allowed, -torch.inf).softmax(-1), out["attn"][i])
    blocked = torch.zeros(model.n_layers, 2, 2, 7, dtype=torch.bool)
    blocked[0, :, 0, 0] = True
    masked = model(IDS, block_keys=blocked, return_attn=True)
    assert masked["logits"].isfinite().all() and not masked["attn"][0][:, :2, :, 0].any()
    assert masked["attn"][0][:, 2:, 0, 0].eq(1).all()
    for mask in (blocked[0], blocked[0, :, 0]):
        result = model(IDS, block_keys=mask, return_attn=True)
        assert not result["attn"][0][:, :2, :, 0].any()


@torch.no_grad()
def test_unbounded_cache_growth(model: HybridLM) -> None:
    ids = IDS[:1].repeat(1, 10)
    cache = KVCache(model.n_layers)
    model(ids[:, :64], cache=cache, keep_last=1)
    result = model(ids[:, 64:], cache=cache, keep_last=1)
    assert cache.length == 70
    _close(result["logits"], model(ids, keep_last=1)["logits"])
    if model.kind == "gemma4":
        assert [cache.get(i)[0].size(-1) for i in range(2)] == [8, 16]
        assert cache.cache_k[2:] == [None, None]


@torch.no_grad()
def test_rolling_window(model: HybridLM) -> None:
    cache = KVCache(model.n_layers, window_size=3)
    parts = [model(IDS[:, i:i+1], cache=cache)["logits"] for i in range(7)]
    expected = torch.cat(parts, 1)
    assert cache.length == 3 and cache.pos.tolist() == [[4, 5, 6]] * 2
    cache.reset()
    _close(model(IDS, cache=cache)["logits"], expected)
    cache.reset()
    model(IDS[:, :3], cache=cache)
    _close(model(IDS[:, 3:5], cache=cache)["logits"], expected[:, 3:5])
    _close(model(IDS[:, 5:], cache=cache)["logits"], expected[:, 5:])


@torch.no_grad()
def test_generation_and_validation(model: HybridLM) -> None:
    prompt = IDS[:1, :4]
    seq = prompt
    for _ in range(3):
        seq = torch.cat([seq, model(seq, keep_last=1)["logits"].argmax(-1)], 1)
    assert torch.equal(model.greedy_generate(prompt, 3), seq[:, 4:])
    assert torch.equal(model.greedy_generate(prompt, 3, {int(seq[0, 4])}), seq[:, 4:5])
    with pytest.raises(ValueError, match="position_ids"):
        model(IDS, position_ids=POS[:1])
    with pytest.raises(ValueError, match="attention slots"):
        model(IDS, cache=KVCache(1))


def test_local_loader_strict(tmp_path: Path) -> None:
    cfg = _tiny(True)
    cfg["tie_word_embeddings"] = False
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(FileNotFoundError):
        load_hybrid(tmp_path, torch.float32)
    weights = {"model." + k: v for k, v in HybridLM(_config(cfg)).state_dict().items()}
    filename = str(tmp_path / "model.safetensors")
    weights["lm_head.weight"] = weights.pop("model.lm_head.weight")
    save_file(weights, filename)
    model, _ = load_hybrid(tmp_path, torch.bfloat16)
    assert model.embed_tokens.weight.dtype == torch.bfloat16
    assert model.layers[0].linear_attn.A_log.dtype == torch.float32
    assert model(IDS)["logits"].isfinite().all()
    del weights["lm_head.weight"]
    save_file(weights, filename)
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        load_hybrid(tmp_path, torch.float32)
    weights["model.norm.weight"] = torch.zeros(1)
    save_file(weights, filename)
    with pytest.raises(ValueError, match="norm.weight"):
        load_hybrid(tmp_path, torch.float32)