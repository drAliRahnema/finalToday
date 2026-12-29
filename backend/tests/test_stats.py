"""Tests for the statistical/reproducibility helpers synced with myTest."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.stats import rankdata

from app.engine.kv_cache import KVCache
from app.engine.kv_methods.base import EvictionMethod, LayerContext
from app.engine.methods import rank_metrics
from app.stats import (
    bootstrap_ci,
    budget_order_stability,
    compare_policy_vs_random,
    config_fingerprint,
    fractional_ranks,
    holm_bonferroni,
    mulberry32,
    paired_wilcoxon_greater,
    partial_spearman_rank,
    rank_r2,
    sanity_verdict,
    select_token_groups,
    spearman_rank,
)


def test_fractional_ranks_match_scipy_and_sanitize_nonfinite() -> None:
    values = [3.0, 1.0, 3.0, float("nan"), 2.0, float("inf")]
    expected = rankdata([3.0, 1.0, 3.0, 0.0, 2.0, 0.0], method="average")
    np.testing.assert_allclose(fractional_ranks(values), expected)
    assert fractional_ranks([]) == []


def test_paired_wilcoxon_greater_basic_properties() -> None:
    assert paired_wilcoxon_greater([], []) == 1.0
    assert paired_wilcoxon_greater([1.0, 2.0], [1.0, 2.0]) == 1.0
    assert paired_wilcoxon_greater([-1.0, -2.0, -3.0, -4.0], [0.0] * 4) > 0.95
    p_small = paired_wilcoxon_greater([1.0, 2.0, 3.0, 4.0], [0.0] * 4)
    assert 0.04 < p_small < 0.06
    p_large = paired_wilcoxon_greater(list(range(1, 21)), [0.0] * 20)
    assert 0.0 < p_large <= 1.0 and p_large < 1e-4
    # exact ties among |diff| use the tie correction and stay deterministic
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0.0, 0.0, 0.0, 1.0, 1.0]
    assert paired_wilcoxon_greater(x, y) == paired_wilcoxon_greater(x, y)


def test_holm_bonferroni_is_monotone_and_ignores_nan() -> None:
    adjusted = holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.04, "d": float("nan")})
    assert "d" not in adjusted
    assert adjusted["a"] == pytest.approx(0.03, abs=1e-5)
    assert adjusted["b"] == pytest.approx(0.04, abs=1e-5)
    assert adjusted["c"] == pytest.approx(0.04, abs=1e-5)
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"] <= 1.0


def test_bootstrap_ci_is_seeded_and_bounded() -> None:
    values = [1.0, 2.0, 3.0, 4.0, float("nan"), float("inf")]
    first = bootstrap_ci(values, B=200, seed=7)
    second = bootstrap_ci(values, B=200, seed=7)
    assert first == second
    assert first["n"] == 4
    assert first["mean"] == pytest.approx(2.5, abs=1e-6)
    assert first["lo"] <= first["mean"] <= first["hi"]
    empty = bootstrap_ci([])
    assert empty["n"] == 0 and math.isnan(empty["mean"])
    assert mulberry32(1)() != mulberry32(2)()


def test_seeded_token_groups_and_sanity_verdict() -> None:
    scores = [0.0] * 4 + [float(i) for i in range(1, 41)]
    groups = select_token_groups(scores, sink=4, frac=0.25, seed=11)
    assert groups == select_token_groups(scores, sink=4, frac=0.25, seed=11)
    assert groups["k"] == 10
    for key in ("top", "random", "bottom"):
        assert len(groups[key]) == 10 and len(set(groups[key])) == 10
    assert all(i >= 4 for group in groups.values() if isinstance(group, list) for i in group)

    verdict = sanity_verdict(scores, sink=4, frac=0.25, seed=11)
    assert verdict["label"] == "strong" and verdict["order_ok"]
    assert verdict["p_top_gt_random_holm"] < 0.05 and verdict["p_random_gt_bottom_holm"] < 0.05
    small = sanity_verdict([1.0, 2.0, 3.0, 4.0], sink=1, frac=0.2)
    assert small["label"] == "insufficient"


def test_rank_r2_and_partial_spearman() -> None:
    y = [float(i) for i in range(1, 21)]
    x = [float(i) for i in range(1, 21)]
    noise = [((i * 7) % 11) for i in range(20)]
    assert rank_r2(y, [x]) == pytest.approx(1.0, abs=1e-3)
    assert 0.0 <= rank_r2(y, [noise]) <= 1.0
    assert abs(partial_spearman_rank(y, x, [x])) < 0.1
    assert partial_spearman_rank(y, x, [noise]) > 0.8


def test_compare_policy_vs_random_contract() -> None:
    empty = compare_policy_vs_random([], [])
    assert empty["n"] == 0 and empty["p"] == 1.0 and math.isnan(empty["ci"]["mean"])
    result = compare_policy_vs_random([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
    assert result["n"] == 4
    assert result["diff_mean"] == pytest.approx(4.0)
    assert result["p"] < 0.1 and result["ci"]["lo"] <= 4.0 <= result["ci"]["hi"]
    skipped = compare_policy_vs_random([1.0, float("nan"), 3.0], [2.0, 4.0, float("inf")])
    assert skipped["n"] == 1 and skipped["diff_mean"] == pytest.approx(1.0)


def test_base_determinism_contracts() -> None:
    scores = np.zeros((2, 10, 4), dtype=np.float32)
    attn = np.zeros((2, 10, 10), dtype=np.float32)
    ctx = LayerContext(
        seq_len=10, num_heads=2, head_dim=4, keys=scores, queries=scores, attn=attn,
        budget=5, sink_tokens=4,
    )
    protected = ctx.protected(recent=4)
    assert protected.sum() == 5
    assert protected[[0, 1, 2, 3, 9]].all() and not protected[8]

    tie = EvictionMethod._topk_mask(np.array([1.0, 5.0, 5.0, 5.0, 2.0]), 2)
    assert tie.tolist() == [False, True, True, False, False]

    small = LayerContext(
        seq_len=5, num_heads=2, head_dim=4, keys=np.zeros((2, 5, 4), dtype=np.float32),
        queries=np.zeros((2, 5, 4), dtype=np.float32), attn=np.zeros((2, 5, 5), dtype=np.float32),
        budget=3,
    )
    per_head = np.array([[False, False, True, False, False], [False, True, False, False, False]])
    projected = EvictionMethod._project_heads(
        small, per_head, np.array([0.1, 0.2, 0.9, 0.8, 0.7]),
        np.array([True, False, False, False, False]),
    )
    assert projected.tolist() == [True, True, True, False, False]

    constant = rank_metrics(np.ones(12), np.arange(12, dtype=float), 0.2, sink=4)
    assert constant["spearman"] is None and constant["kendall"] is None


def test_spearman_and_x5_budget_stability() -> None:
    assert spearman_rank([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert spearman_rank([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert spearman_rank([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0
    by_budget = {
        0.2: {"a": 0.9, "b": 0.5, "c": 0.1},
        0.35: {"a": 0.9, "b": 0.4, "c": 0.1},
        0.5: {"a": 0.1, "b": 0.5, "c": 0.9},
    }
    report = budget_order_stability(by_budget, base_budget=0.2, top_n=2)
    assert report["budget_percent"] == 20.0
    assert report["by_budget"][0]["spearman_order_vs_base"] == 1.0
    assert report["by_budget"][1]["spearman_order_vs_base"] == pytest.approx(1.0)
    assert report["by_budget"][2]["spearman_order_vs_base"] == pytest.approx(-1.0)
    assert report["by_budget"][0]["top"] == ["a", "b"]
    assert report["mean_order_stability_rho"] == pytest.approx(0.0)
    assert budget_order_stability({})["by_budget"] == []


def test_config_fingerprint_is_stable_and_readable() -> None:
    fp = config_fingerprint(
        "Qwen/Qwen3-0.6B", sink=4, m=100, m_eff=12, budget_percent=20.0,
        dtype="bfloat16", seed=1234,
    )
    assert fp["model_id"] == "Qwen/Qwen3-0.6B"
    assert fp["compact_string"] == (
        "Qwen3-0.6B | remove_gap | kl | sink=4 | m=100 (eff=12) | budget=20% | bfloat16 | seed=1234"
    )
    assert config_fingerprint("google/gemma-3-270m", m=2)["compact_string"].startswith(
        "gemma-3-270m | remove_gap | kl | sink=4 | m=2 |"
    )


def test_cache_keep_columns_deduplicates_sorts_and_checks_mask() -> None:
    cache = KVCache(2, 8)
    keys = torch.arange(1, 9, dtype=torch.float32).view(1, 1, 8, 1).expand(1, 1, 8, 2).clone()
    values = keys * 10
    cache.append(0, keys, values)
    cache.append(1, keys, values)
    cache.ptr_cur = 8
    cache.pos = torch.arange(8)[None]
    cache.keep_columns(torch.tensor([5, 2, 5, -1, 99, 0]))
    assert cache.length == 3
    assert cache.pos.tolist() == [[0, 2, 5]]
    torch.testing.assert_close(cache.get(0)[0][0, 0, :, 0], torch.tensor([1.0, 3.0, 6.0]))
    with pytest.raises(ValueError):
        cache.keep_columns(torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError):
        cache.keep_columns(torch.tensor([[0, 1]]))
    with pytest.raises(ValueError):
        cache.keep_columns(torch.tensor([0.5]))
    cache.keep_columns(torch.tensor([99]))
    assert cache.length == 0 and cache.pos.shape == (1, 0)


def test_rank_metrics_handles_nonfinite_scores() -> None:
    y = np.arange(10, dtype=float)
    s = np.arange(10, dtype=float)
    clean = rank_metrics(y, s, 0.25, sink=2)
    bad = s.copy()
    bad[3] = np.nan
    bad[4] = np.inf
    guarded = rank_metrics(y, bad, 0.25, sink=2)
    assert guarded["spearman"] is not None and math.isfinite(guarded["spearman"])
    assert guarded["kendall"] is not None
    assert clean["recall_at_k"] is not None
    with pytest.raises(ValueError):
        rank_metrics(y, s[:-1], 0.25)
