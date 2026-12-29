"""Offline checks with tiny, independently initialized Transformers decoders."""
from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import transformers
from safetensors.torch import save_file
from torch import Tensor, nn

from app import reference_ch5 as pin
from app.engine.extra_models import EXTRA_MODELS, EXTRA_SPECS, _frequencies, load_extra
from app.engine.kv_cache import KVCache
from app.engine.methods import capture_layers
from app.engine.models_scratch import ScratchLM
from app.engine.oracle import _build_removed_batch
from app.registry import MODEL_SPECS

CASES = {
    "llama2": "Llama", "llama3": "Llama", "llama32": "Llama",
    "qwen3_moe": "Qwen3Moe", "olmo3": "Olmo3", "tiny_aya": "Cohere2",
}
IDS = torch.tensor([[1, 7, 3, 11, 5, 13, 9], [2, 8, 3, 4, 10, 6, 12]])
FULL, LOCAL = "full_attention", "sliding_attention"


def _reference(case: str) -> nn.Module:
    """Use constructors only, never from_pretrained or a tokenizer."""
    name = CASES[case]
    if not hasattr(transformers, name + "Config"):
        pytest.skip(f"Transformers {transformers.__version__} lacks {name}")
    options: dict[str, Any] = dict(
        vocab_size=61, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4 if case == "llama2" else 2,
        max_position_embeddings=131072, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        attn_implementation="eager", tie_word_embeddings=case in {"llama32", "tiny_aya"},
    )
    if case in {"llama3", "llama32", "olmo3"}:
        options["rope_theta"] = 500000.0
    if case in {"tiny_aya", "olmo3"}:
        options.update(layer_types=[LOCAL, FULL], sliding_window=3)
    if case == "llama32":
        options.update(rope_scaling=dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0,
                                         high_freq_factor=4.0, original_max_position_embeddings=8192))
    elif case == "olmo3":
        options.update(max_position_embeddings=65536, rms_norm_eps=1e-6, rope_scaling=dict(
            rope_type="yarn", factor=8.0, original_max_position_embeddings=8192,
            beta_fast=32.0, beta_slow=1.0, attention_factor=1.2079441541679836))
    elif case == "tiny_aya":
        options.update(rope_theta=50000.0, logit_scale=0.37)
    elif case == "qwen3_moe":
        options.update(head_dim=16, rope_theta=1000000.0, num_experts=4,
                       num_experts_per_tok=2, moe_intermediate_size=16, norm_topk_prob=True)
    cfg = getattr(transformers, name + "Config")(**options)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(931)
        return getattr(transformers, name + "ForCausalLM")(cfg).eval()


def _checkpoint(root: Path, ref: nn.Module, *, legacy: bool = False) -> None:
    """Write modern fused weights or split HF shards in pytest's temporary directory."""
    raw = ref.config.to_dict()
    state = dict(ref.state_dict())
    if raw["tie_word_embeddings"]:
        state.pop("lm_head.weight")
    if legacy:
        if "num_local_experts" in raw:
            raw["num_experts"] = raw.pop("num_local_experts")
        ropes = raw.pop("rope_parameters", {})
        if ropes:
            rope = dict(ropes.get(FULL, ropes))
            raw["rope_theta"] = rope.pop("rope_theta")
            raw["rope_scaling"] = rope if rope["rope_type"] != "default" else None
        for key in list(state):
            if key.endswith(".experts.gate_up_proj"):
                prefix = key.removesuffix("gate_up_proj")
                down = state.pop(prefix + "down_proj")
                for i, pair in enumerate(state.pop(key)):
                    gate, up = pair.chunk(2)
                    for part, tensor in (("gate", gate), ("up", up), ("down", down[i])):
                        state[f"{prefix}{i}.{part}_proj.weight"] = tensor.clone()
    (root / "config.json").write_text(json.dumps(raw))
    if not legacy:
        save_file(state, root / "model.safetensors")
        return
    mapping = {key: f"part-{i % 2}.safetensors" for i, key in enumerate(state)}
    for file in set(mapping.values()):
        save_file({key: value for key, value in state.items() if mapping[key] == file}, root / file)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


def _close(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("legacy", [False, True], ids=["native", "split-shards"])
@torch.no_grad()
def test_hf_logits_and_post_rotation_tensors(tmp_path: Path, case: str, legacy: bool) -> None:
    ref = _reference(case)
    _checkpoint(tmp_path, ref, legacy=legacy)
    model, cfg = load_extra(tmp_path, torch.float32)
    assert isinstance(model, ScratchLM) and not model.training
    assert cfg["family"] == ("llama3" if case == "llama32" else case)
    assert (model.lm_head.weight is model.embed_tokens.weight) == ref.config.tie_word_embeddings
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in ref.parameters())
    positions = torch.arange(IDS.size(1))[None] + torch.tensor([[0], [10000]])
    module = import_module(type(ref.model.layers[0].self_attn).__module__)
    # The eager boundary receives the real, normalized and rotated Q/K before KV repeat.
    with patch.object(module, "eager_attention_forward", wraps=module.eager_attention_forward) as eager:
        expected = ref(IDS, position_ids=positions, use_cache=False, output_attentions=True)
    result = model(IDS, position_ids=positions, return_attn=True, return_qkv=True)
    _close(result["logits"], expected.logits)
    assert len(eager.call_args_list) == len(result["qkv"]) == len(result["attn"]) == model.n_layers
    for i, call in enumerate(eager.call_args_list):
        _close(result["attn"][i], expected.attentions[i])
        for actual, target in zip(result["qkv"][i], call.args[1:4], strict=True):
            _close(actual, target)


@pytest.mark.parametrize("case", CASES)
@torch.no_grad()
def test_remove_gap_prefill_decode_and_masks(tmp_path: Path, case: str) -> None:
    ref = _reference(case)
    _checkpoint(tmp_path, ref)
    model, _ = load_extra(tmp_path, torch.float32)
    ids, pos = _build_removed_batch(IDS[:1, :5], IDS[:1, 5:], [1, 3], compact=False)
    full = model(ids, position_ids=pos, return_attn=True, return_qkv=True, return_hidden=True)
    # HF normally counts compact slots for sliding windows. Supply absolute-distance
    # masks explicitly so the comparison exercises the actual remove_gap protocol.
    dist = pos[:, None, :, None] - pos[:, None, None, :]
    masks = {FULL: dist >= 0, LOCAL: (dist >= 0) & (dist < 3)}
    additive = {name: torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf)
                for name, mask in masks.items()}
    mask = additive if case in {"tiny_aya", "olmo3"} else additive[FULL]
    _close(full["logits"], ref(ids, position_ids=pos, attention_mask=mask, use_cache=False).logits)
    if case in {"tiny_aya", "olmo3"}:
        assert full["attn"][0][0, :, 2, 0].eq(0).all()
        assert full["attn"][0][1, :, 2, 0].gt(0).all()
        assert full["attn"][1][:, :, 2, 0].gt(0).all()
    cache = model(ids[:, :3], position_ids=pos[:, :3], return_cache=True)["cache"]
    assert isinstance(cache, KVCache) and cache.length == 3
    out = model(ids[:, 3:], cache=cache, position_ids=pos[:, 3:], keep_last=1,
                return_qkv=True, return_hidden=True, return_attn=True)
    assert out["cache"] is cache and cache.length == ids.size(1)
    assert torch.equal(cache.pos, pos)
    _close(out["logits"], full["logits"][:, -1:])
    _close(out["hidden"], full["hidden"][:, 3:])
    for i, (q, k, v) in enumerate(out["qkv"]):
        _close(out["attn"][i], full["attn"][i][:, :, 3:])
        _close(q, full["qkv"][i][0][:, :, 3:])
        _close(k, full["qkv"][i][1])
        _close(v, full["qkv"][i][2])
        _close(k, cache.get(i)[0])
        _close(v, cache.get(i)[1])
    cache.keep_columns(torch.tensor([0, 2, 4]))
    step = model(IDS[:, -1:], cache=cache, return_attn=True)
    assert torch.equal(cache.pos, torch.cat([pos[:, [0, 2, 4]], pos[:, -1:] + 1], 1))
    assert step["attn"][0].shape == (2, model.n_heads, 1, 4)
    block = torch.zeros(model.n_layers, 2, model.n_kv_heads, ids.size(1), dtype=torch.bool)
    block[0, 0, 0, 0] = True
    masked = model(ids, position_ids=pos, block_keys=block, return_attn=True)
    assert masked["logits"].isfinite().all()
    group = model.n_heads // model.n_kv_heads
    assert masked["attn"][0][0, :group, :, 0].eq(0).all()
    _close(masked["attn"][0][0, group:], full["attn"][0][0, group:])
    shared = model(ids, block_keys=block[0, :, 0], return_attn=True)
    assert all(probs[0, :, :, 0].eq(0).all() for probs in shared["attn"])


def test_specs_match_registry_schema() -> None:
    schema = MODEL_SPECS["Qwen/Qwen3-0.6B"].keys()
    assert EXTRA_MODELS.keys() == EXTRA_SPECS.keys()
    assert set(EXTRA_MODELS.values()) == {"llama2", "llama3", "olmo3", "qwen3_moe", "tiny_aya"}
    for repo, spec in EXTRA_SPECS.items():
        assert schema <= spec.keys() and spec["id"] == repo and spec["family"] == EXTRA_MODELS[repo]
        assert spec["num_layers"] == len(spec["layer_types"])
        assert spec["num_heads"] % spec["num_kv_heads"] == 0
    assert EXTRA_SPECS["meta-llama/Llama-3.2-1B"]["head_dim"] == 64
    assert EXTRA_SPECS["Qwen/Qwen3-30B-A3B-Base"]["moe_intermediate_size"] == 768


@pytest.mark.parametrize("case", CASES)
@torch.no_grad()
def test_bfloat16_and_policy_capture(tmp_path: Path, case: str) -> None:
    ref = _reference(case)
    _checkpoint(tmp_path, ref, legacy=True)
    model, _ = load_extra(tmp_path, torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert all(b.dtype == torch.float32 for b in model.buffers())
    ids = IDS[:1]
    expected = ref.to(torch.bfloat16)(ids, use_cache=False).logits
    out = model(inputs_embeds=model._embed(ids), return_qkv=True, return_attn=True)
    torch.testing.assert_close(out["logits"].float(), expected.float(), atol=0.005, rtol=0.02)
    layers = capture_layers(model, ids)
    assert len(layers) == model.n_layers
    for i, (attn, queries, keys) in enumerate(layers):
        q, k, _ = out["qkv"][i]
        expanded = k[0].repeat_interleave(model.n_heads // model.n_kv_heads, 0)
        assert (attn == out["attn"][i][0].float().numpy()).all()
        assert (queries == q[0].float().numpy()).all()
        assert (keys == expanded.float().numpy()).all()


@pytest.mark.parametrize("name,dim", [("llama3.2", 64), ("olmo3", 128)])
def test_real_head_width_scaled_rope_against_pin(name: str, dim: int) -> None:
    if not (pin.DEFAULT_ROOT / ".git").exists():
        pytest.skip("Requires local pinned LLMs-from-scratch checkout")
    family = next(f for f in pin._FAMILIES if f.name == name)
    notebook = pin._load(pin.DEFAULT_ROOT, family, False)
    settings = pin._config(name)
    if name == "llama3.2":
        args = dict(freq_config=settings["rope_freq"])
        params = dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0)
    else:
        args = dict(rope_type="yarn", rope_factor=8.0, attention_factor=settings["rope_attention_factor"])
        params = dict(rope_type="yarn", factor=8.0, attention_factor=1.2079441541679836)
    cos, sin = notebook.compute_rope_params(dim, 500000.0, 8194, **args)
    inv, scale = _frequencies(dim, dict(params, rope_theta=500000.0, original_max_position_embeddings=8192))
    angle = inv.repeat(2) * 8193
    _close(angle.cos() * scale, cos[-1])
    _close(angle.sin() * scale, sin[-1])


def test_missing_corrupt_and_unsupported_weights(tmp_path: Path) -> None:
    ref = _reference("llama2")
    config = tmp_path / "config.json"
    config.write_text(ref.config.to_json_string(use_diff=False))
    with pytest.raises(FileNotFoundError, match="safetensors"):
        load_extra(tmp_path, torch.float32)
    state = dict(ref.state_dict())
    state.pop("lm_head.weight")
    state["model.norm.weight"] = torch.zeros(1)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="size mismatch") as exc:
        load_extra(tmp_path, torch.float32)
    assert "lm_head.weight" in str(exc.value)
    config.write_text(json.dumps({"model_type": "qwen3"}))
    with pytest.raises(ValueError, match="model_type"):
        load_extra(tmp_path, torch.float32)