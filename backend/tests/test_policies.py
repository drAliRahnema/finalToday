"""CPU regression tests for static KV policy adapters, not paper parity tests."""
from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest

from app.engine.kv_methods import LayerContext, SelectionResult, available_methods, get_method
from app.engine.kv_methods.foresightkv import _block_scores
from app.engine.kv_methods.kivi import _quant_error_uniform
from app.engine.kv_methods.palu import PALU
from app.engine.kv_methods.quest import page_bounds
from app.engine.kv_methods.snapkv import observation_window_attention
from app.engine.kv_methods.specattn import SpecAttn

BASELINES = ("full_kv", "random", "first_k", "last_k")
POLICIES = (
    "streaming_llm", "h2o", "duet", "rdkv", "snapkv", "adakv", "pyramidkv",
    "sparq", "quest", "rocketkv", "specattn", "foresightkv", "kvpop", "kvzip",
    "lukv", "duo_attention", "fastgen", "kivi", "kvquant", "palu", "mmr_greedy",
)


def context(n: int, budget: int, window: int = 32, sink: int = 4, heads: int = 3) -> LayerContext:
    """Build immutable causal attention consistent with the final query and keys."""
    rng = np.random.default_rng(42)
    q, k = rng.standard_normal((2, heads, n, 8), dtype=np.float32)
    a = np.tril(np.exp((q @ k.swapaxes(1, 2)) / np.sqrt(8))).astype(np.float32)
    a /= a.sum(axis=-1, keepdims=True)
    for array in (q, k, a):
        array.setflags(write=False)
    return LayerContext(n, heads, 8, k, q, a, budget, sink, window, rng=rng)


def select(name: str, ctx: LayerContext) -> SelectionResult:
    """Exercise the same registry lookup as the benchmark."""
    return get_method(name).select_keep_mask(ctx)


def test_registry() -> None:
    assert len(BASELINES) == 4 and len(POLICIES) == 21
    assert available_methods() == sorted(BASELINES + POLICIES)


def test_optional_diagnostics(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="app.engine.kv_methods.base"):
        select("last_k", context(6, 2))
    assert "policy=last_k" in caplog.text and "kept=[4, 5]" in caplog.text


@pytest.mark.parametrize("name", BASELINES + POLICIES)
@pytest.mark.parametrize(("n", "budget", "window"), [
    (1, 0, 32), (1, 1, 32), (12, 2, 32), (13, 4, 0), (32, 7, 32), (33, 8, 4),
    (39, 7, 32), (70, 33, 32), (104, 40, 32), (113, 112, 16), (100, 100, 32), (8, 12, 2),
])
def test_contract(name: str, n: int, budget: int, window: int) -> None:
    ctx = context(n, budget, window)
    result = select(name, ctx)
    assert result.keep_mask.shape == (n,) and result.keep_mask.dtype == np.bool_
    assert result.keep_mask.sum() == (n if name == "full_kv" else min(n, budget))
    assert result.scores is not None and result.scores.shape == (n,)
    assert np.isfinite(result.scores).all()
    if result.per_head_keep_mask is not None:
        heads = result.per_head_keep_mask
        assert heads.shape == (ctx.num_heads, n) and heads.dtype == np.bool_
        if budget == 0:
            assert not heads.any()
        if budget >= n:
            assert heads.all()
    assert all(not x.flags.writeable for x in (ctx.keys, ctx.queries, ctx.attn))


def test_baselines_and_streaming() -> None:
    ctx = context(12, 5, sink=2)
    for name, expected in (("first_k", range(5)), ("last_k", range(7, 12)),
                           ("streaming_llm", [0, 1, 9, 10, 11])):
        np.testing.assert_array_equal(np.flatnonzero(select(name, ctx).keep_mask), list(expected))
    random = select("random", ctx)
    np.testing.assert_array_equal(random.keep_mask, select("random", context(12, 5)).keep_mask)
    assert random.scores is not None
    assert random.scores[random.keep_mask].min() >= random.scores[~random.keep_mask].max()


@pytest.mark.parametrize("name", ["streaming_llm", "duet", "duo_attention", "lukv", "specattn"])
def test_tight_prefix_before_suffix(name: str) -> None:
    ctx = context(39, 7, sink=2)
    np.testing.assert_array_equal(np.flatnonzero(select(name, ctx).keep_mask), [0, 1, 34, 35, 36, 37, 38])


@pytest.mark.parametrize("name", ["snapkv", "pyramidkv", "adakv", "rocketkv", "kivi", "foresightkv"])
def test_tight_suffix(name: str) -> None:
    result = select(name, context(39, 7))
    assert result.keep_mask[-7:].all()


def test_h2o_overlap_and_raw_attention_rankings() -> None:
    ctx = context(20, 6, heads=1)
    # Last two columns are heavy hitters as well as being in the recent band.
    a = np.eye(20)[None]
    a[0, 1:18] = 0
    a[0, 1:18, 0] = 1
    a[0, 1:18, 0] -= 0.1
    a[0, np.arange(1, 18), np.arange(1, 18)] = 0.1
    ctx = replace(ctx, attn=a)
    h2o = select("h2o", ctx)
    assert h2o.per_head_keep_mask is not None and h2o.per_head_keep_mask.sum() == 4
    assert h2o.keep_mask.sum() == 6 and h2o.keep_mask[-2:].all()
    for name, divisor in (("h2o", 1), ("duo_attention", 1), ("fastgen", 20), ("rdkv", 1)):
        np.testing.assert_allclose(select(name, ctx).scores, a.sum(axis=(0, 1)) / divisor)
    np.testing.assert_allclose(select("kvzip", ctx).scores, a.max(axis=(0, 1)))


def test_rdkv_independent_head_quotas() -> None:
    ctx = context(10, 3, heads=2)
    a = np.stack([np.eye(10), np.eye(10)])
    a[1] = 0
    a[1, :, 0] = 1
    result = select("rdkv", replace(ctx, attn=a))
    assert result.per_head_keep_mask is not None
    np.testing.assert_array_equal(result.per_head_keep_mask.sum(axis=1), [3, 3])
    assert result.info["head_kept_min"] == result.info["head_kept_max"] == 3


def test_window_pool_and_depth_schedule() -> None:
    ctx = replace(context(80, 24, 4), num_layers=3)
    scores, w = observation_window_attention(ctx)
    expected = np.stack([np.convolve(row, np.ones(5) / 5, "same")
                         for row in ctx.attn[:, -w:, :-w].sum(axis=1)])
    np.testing.assert_allclose(scores[:, :-w], expected, atol=1e-7)
    for depth, prefix in enumerate((39, 20, 1)):
        layer = select("pyramidkv", replace(ctx, layer_idx=depth))
        assert layer.per_head_keep_mask is not None
        assert (layer.per_head_keep_mask.sum(axis=1) == prefix + w).all()
        assert layer.keep_mask.sum() == 24 and layer.keep_mask[-w:].all()
        np.testing.assert_allclose(layer.scores, scores.max(axis=0))
    adaptive = select("adakv", ctx)
    assert adaptive.per_head_keep_mask is not None
    np.testing.assert_array_equal(adaptive.per_head_keep_mask[:, :-w].sum(axis=1),
                                  adaptive.info["head_capacity"])


@pytest.mark.parametrize("name", ["duet", "lukv"])
@pytest.mark.parametrize("budget", [5, 23, 55, 66])
def test_reserved_slots_count_once(name: str, budget: int) -> None:
    ctx = context(67, budget, 7, 2, 5)
    heads = select(name, ctx).per_head_keep_mask
    assert heads is not None and heads.sum() == 5 * budget
    assert heads[:, :2].all() and heads[:, -min(7, budget - 2):].all()


def test_signed_page_bounds_and_short_last_page() -> None:
    keys = np.array([[-3, 2], [-5, 7], [-8, 4]])
    np.testing.assert_allclose(page_bounds(keys, np.array([1, -2]), 2), [-7 / np.sqrt(2), -16 / np.sqrt(2)])
    result = select("quest", context(33, 8, heads=1))
    active = result.per_head_keep_mask
    assert active is not None and active[0, -1] and active.sum() == 17
    assert result.info["pages_activated"] == 2 and active[0, result.keep_mask].all()


def test_sparq_restricts_channels_and_voting_heads() -> None:
    ctx = context(4, 1, heads=2)
    q, k = np.zeros_like(ctx.queries), np.zeros_like(ctx.keys)
    q[:, -1, :2] = [2, 1]
    k[0, 0, 0], k[1, 1, 0], k[1, 0, 1] = 1, 2, 100
    result = select("sparq", replace(ctx, keys=k, queries=q))
    assert result.info["channels_used"] == 1
    assert result.keep_mask[1]  # head 1 did not nominate token 0


def test_specattn_draft_ties_and_rounding() -> None:
    ctx = context(3, 1, sink=0)
    draft = np.array([[[1, 0, 0], [0.5, 0.5, 0], [0.4, 0.4, 0.1999999]]])
    ctx = replace(ctx, aux={"attn_draft": draft})
    np.testing.assert_allclose(SpecAttn(0.5).select_keep_mask(ctx).scores, [1, 1 / 3, 0])
    np.testing.assert_allclose(SpecAttn(1).select_keep_mask(ctx).scores, [1, 2 / 3, 1 / 3])
    assert select("specattn", ctx).info["draft_source"] == "shallow-layer-attn"


def test_teacher_scores_use_only_later_prompt_queries() -> None:
    ctx = context(261, 10, 4, 1)
    result = select("kvpop", ctx)
    expected = []
    for t in range(ctx.seq_len):
        mass = ctx.attn[:, t + 4:, t].mean(axis=1).max() if t + 4 < ctx.seq_len else 0.0
        expected.append(np.log(1e-8 + mass) + (ctx.seq_len - 1 - t) * np.log(0.99))
    np.testing.assert_allclose(result.scores, expected, atol=1e-6)
    assert result.keep_mask[0] and result.keep_mask[-4:].all()
    np.testing.assert_allclose(_block_scores(ctx.attn, 4)[:, -1], ctx.attn[:, -1] / 4)
    golden = select("foresightkv", ctx)
    assert golden.info["start_block"] == 3 and golden.keep_mask[-4:].all()


def test_key_quantization_and_sparse_outlier() -> None:
    x = np.array([[0, 100], [1, 120], [6, 160]])
    np.testing.assert_allclose(_quant_error_uniform(x, 2, 0), [[0, 0], [1, 0], [0, 0]])
    ctx = context(55, 1, sink=0)
    keys = np.zeros_like(ctx.keys)
    keys[0, 37, 1] = 100
    assert select("kvquant", replace(ctx, keys=keys)).keep_mask[37]


def test_palu_ranks_and_per_position_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = context(35, 7, heads=5)
    result = select("palu", ctx)
    assert sum(result.info["group_ranks"]) == 4  # two matrices with 8 columns, not 32
    np.testing.assert_array_equal(PALU(rank_frac=1).select_keep_mask(ctx).scores, np.zeros(35))

    def fail_eigh(*args: object, **kwargs: object) -> None:
        raise np.linalg.LinAlgError("test fallback")

    monkeypatch.setattr(np.linalg, "eigh", fail_eigh)
    expected = np.linalg.norm(ctx.keys, axis=-1).sum(axis=0)
    np.testing.assert_allclose(select("palu", ctx).scores, expected / expected.max(), atol=1e-6)


def test_mmr_signed_similarity_with_no_sinks() -> None:
    ctx = context(3, 2, sink=0, heads=1)
    keys = np.zeros_like(ctx.keys)
    keys[0, 0, 0], keys[0, 1, 1], keys[0, 2, 0] = 1, 1, -1
    result = select("mmr_greedy", replace(ctx, keys=keys, attn=np.eye(3)[None]))
    np.testing.assert_array_equal(result.keep_mask, [True, False, True])