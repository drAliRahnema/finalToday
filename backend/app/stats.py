"""Statistical and reproducibility helpers synced with ``myTest`` best practices.

The pure functions here are a Python port of the statistical verdict engine in
``bulbal1370/myTest`` (``src/utils/statisticalVerdictEngine.ts`` and the
matching helpers in ``src/utils/optimizedKvCacheEngine.ts``) at commit
``2e4b540602dcd5a5b011cc7666fd21dfef743d47``:

* average-tie fractional ranks (scipy ``rankdata`` compatible);
* one-sided paired Wilcoxon signed-rank test with tie and continuity corrections;
* Holm--Bonferroni family-wise error control;
* seeded percentile bootstrap confidence intervals;
* rank-OLS R^2 and partial Spearman correlation;
* seeded Top/Random/Bottom token-group selection and the F3 sanity verdict;
* a compact reproducibility configuration fingerprint.

Everything is deterministic for a given seed and uses only the standard
library so the summary pipeline stays dependency-light.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence


def mulberry32(seed: int) -> Callable[[], float]:
    """Return a deterministic uniform-[0, 1) generator matching myTest."""
    a = int(seed) & 0xFFFFFFFF

    def nxt() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return nxt


def fractional_ranks(values: Sequence[float]) -> list[float]:
    """Average-tie fractional ranks (matches ``scipy.stats.rankdata``)."""
    n = len(values)
    if n == 0:
        return []
    indexed = [(float(v) if math.isfinite(float(v)) else 0.0, i) for i, v in enumerate(values)]
    indexed.sort(key=lambda item: (item[0], item[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][0] == indexed[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][1]] = avg_rank
        i = j + 1
    return ranks


def _standard_normal_cdf(z: float) -> float:
    """Abramowitz--Stegun 7.1.26 approximation for Phi(z), as in myTest."""
    sign = -1.0 if z < 0 else 1.0
    x = abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
         + 0.254829592) * t * math.exp(-x * x)
    )
    return 0.5 * (1.0 + sign * y)


def paired_wilcoxon_greater(x: Sequence[float], y: Sequence[float]) -> float:
    """One-sided paired Wilcoxon signed-rank p-value for H1: median(x - y) > 0.

    Normal approximation with tie correction and continuity correction, mirroring
    ``pairedWilcoxonGreater`` in myTest.  Zero differences are discarded.
    """
    n_pairs = min(len(x), len(y))
    if n_pairs == 0:
        return 1.0
    diffs: list[float] = []
    for i in range(n_pairs):
        d = float(x[i]) - float(y[i])
        if math.isfinite(d) and abs(d) > 1e-12:
            diffs.append(d)
    n = len(diffs)
    if n == 0:
        return 1.0

    abs_diffs = [abs(d) for d in diffs]
    ranks = fractional_ranks(abs_diffs)
    w_plus = sum(ranks[i] for i, d in enumerate(diffs) if d > 0)

    sorted_abs = sorted(abs_diffs)
    tie_correction = 0.0
    idx = 0
    while idx < n:
        end = idx
        while end + 1 < n and sorted_abs[end + 1] == sorted_abs[idx]:
            end += 1
        t = end - idx + 1
        if t > 1:
            tie_correction += t * t * t - t
        idx = end + 1

    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - tie_correction / 2.0) / 24.0
    if var_w <= 1e-15:
        return 1.0
    z = (w_plus - mean_w - 0.5) / math.sqrt(var_w)
    p = 1.0 - _standard_normal_cdf(z)
    return max(1e-6, min(1.0, p))


def holm_bonferroni(pvals: Mapping[str, float]) -> dict[str, float]:
    """Holm--Bonferroni adjusted p-values; non-finite inputs are ignored."""
    entries = [
        (key, float(p)) for key, p in pvals.items()
        if isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(float(p))
    ]
    entries.sort(key=lambda item: item[1])
    m = len(entries)
    out: dict[str, float] = {}
    running = 0.0
    for idx, (key, p) in enumerate(entries):
        running = max(running, min(1.0, (m - idx) * p))
        out[key] = round(running, 5)
    return out


def select_token_groups(
    scores: Sequence[float], sink: int, frac: float = 0.2, seed: int = 42
) -> dict[str, Any]:
    """Seeded Top/Random/Bottom non-overlapping groups of identical size K."""
    safe_frac = max(0.05, min(0.5, float(frac)))
    candidates = [
        i for i in range(max(0, int(sink)), len(scores))
        if isinstance(scores[i], (int, float)) and not isinstance(scores[i], bool)
        and math.isfinite(float(scores[i]))
    ]
    if len(candidates) < 2:
        return {"top": [], "random": [], "bottom": [], "k": 0}

    raw_k = max(1, int(math.floor(len(candidates) * safe_frac + 0.5)))
    k = min(raw_k, len(candidates) // 2)
    ordered = sorted(candidates, key=lambda i: (-float(scores[i]), i))
    pool = list(candidates)
    rng = mulberry32(seed)
    for i in range(len(pool) - 1, 0, -1):
        j = int(math.floor(rng() * (i + 1)))
        pool[i], pool[j] = pool[j], pool[i]
    return {
        "top": sorted(ordered[:k]),
        "random": sorted(pool[:k]),
        "bottom": sorted(ordered[-k:]),
        "k": k,
    }


def sanity_verdict(
    scores: Sequence[float],
    sink: int,
    frac: float = 0.2,
    seed: int = 42,
    alpha: float = 0.05,
    min_n: int = 4,
) -> dict[str, Any]:
    """F3-style sanity verdict: Top >> Random >> Bottom with Holm correction."""
    groups = select_token_groups(scores, sink, frac, seed)
    k = int(groups["k"])
    if k == 0:
        return {
            "n": 0, "k_per_group": 0, "mean_top": None, "mean_random": None,
            "mean_bottom": None, "p_top_gt_random": 1.0, "p_random_gt_bottom": 1.0,
            "p_top_gt_bottom": 1.0, "p_random_gt_top": 1.0, "alpha": alpha,
            "label": "insufficient", "order_ok": False, "groups": groups,
        }
    top_vals = sorted((float(scores[i]) for i in groups["top"]), reverse=True)
    rand_vals = sorted((float(scores[i]) for i in groups["random"]), reverse=True)
    bottom_vals = sorted((float(scores[i]) for i in groups["bottom"]), reverse=True)
    mean = lambda arr: sum(arr) / max(1, len(arr))  # noqa: E731
    mean_top, mean_random, mean_bottom = mean(top_vals), mean(rand_vals), mean(bottom_vals)
    p_top_random = paired_wilcoxon_greater(top_vals, rand_vals)
    p_random_bottom = paired_wilcoxon_greater(rand_vals, bottom_vals)
    p_top_bottom = paired_wilcoxon_greater(top_vals, bottom_vals)
    p_random_top = paired_wilcoxon_greater(rand_vals, top_vals)
    p_bottom_top = paired_wilcoxon_greater(bottom_vals, top_vals)
    adjusted = holm_bonferroni({
        "top_gt_random": p_top_random,
        "random_gt_bottom": p_random_bottom,
    })
    p_top_holm = adjusted.get("top_gt_random", p_top_random)
    p_random_holm = adjusted.get("random_gt_bottom", p_random_bottom)
    order_ok = mean_top > mean_random > mean_bottom
    if k < min_n:
        label = "insufficient"
    elif order_ok and p_top_holm < alpha and p_random_holm < alpha:
        label = "strong"
    elif order_ok:
        label = "weak"
    elif (mean_bottom > mean_top and p_bottom_top < alpha) or (
        mean_top < mean_random and p_random_top < alpha
    ):
        label = "inverted"
    else:
        label = "no_signal"
    return {
        "n": k, "k_per_group": k, "mean_top": mean_top, "mean_random": mean_random,
        "mean_bottom": mean_bottom, "p_top_gt_random": p_top_random,
        "p_random_gt_bottom": p_random_bottom, "p_top_gt_random_holm": p_top_holm,
        "p_random_gt_bottom_holm": p_random_holm, "p_top_gt_bottom": p_top_bottom,
        "p_random_gt_top": p_random_top, "alpha": alpha, "label": label,
        "order_ok": order_ok, "groups": groups,
    }


def bootstrap_ci(
    values: Sequence[float], B: int = 1000, seed: int = 42, alpha: float = 0.05
) -> dict[str, Any]:
    """Seeded percentile bootstrap confidence interval for the mean."""
    clean = [
        float(v) for v in values
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    n = len(clean)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = mulberry32(seed)
    resamples = B if B > 0 else 1000
    means = [0.0] * resamples
    for b in range(resamples):
        total = 0.0
        for _ in range(n):
            total += clean[int(math.floor(rng() * n))]
        means[b] = total / n
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (resamples - 1))))
    hi_idx = min(resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * (resamples - 1))))
    raw_mean = sum(clean) / n
    return {
        "mean": round(raw_mean, 6),
        "lo": round(means[lo_idx], 6),
        "hi": round(means[hi_idx], 6),
        "n": n,
    }


def _solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve a small dense system with Gaussian elimination and ridge jitter."""
    m = len(A)
    M = [list(row) + [b[i]] for i, row in enumerate(A)]
    for i in range(m):
        M[i][i] += 1e-8
    for col in range(m):
        pivot = max(range(col, m), key=lambda r: abs(M[r][col]))
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for j in range(col, m + 1):
            M[col][j] /= diag
        for r in range(m):
            if r == col:
                continue
            factor = M[r][col]
            for j in range(col, m + 1):
                M[r][j] -= factor * M[col][j]
    return [row[m] for row in M]


def _ols_residuals(y: Sequence[float], regressors: Sequence[Sequence[float]]) -> list[float]:
    n = len(y)
    if n == 0:
        return []
    p = len(regressors) + 1
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for i in range(n):
        row = [1.0] + [float(reg[i]) for reg in regressors]
        for a in range(p):
            xty[a] += row[a] * float(y[i])
            for b in range(p):
                xtx[a][b] += row[a] * row[b]
    coef = _solve_linear_system(xtx, xty)
    residuals = [0.0] * n
    for i in range(n):
        pred = coef[0]
        for j, reg in enumerate(regressors):
            pred += coef[j + 1] * float(reg[i])
        residuals[i] = float(y[i]) - pred
    return residuals


def rank_r2(y: Sequence[float], regressors: Sequence[Sequence[float]]) -> float:
    """Share of rank(y) variance explained by rank(regressors), matching myTest."""
    if len(y) < 4 or not regressors:
        return 0.0
    ry = fractional_ranks(y)
    rz = [fractional_ranks(reg) for reg in regressors]
    residuals = _ols_residuals(ry, rz)
    mean_y = sum(ry) / len(ry)
    ss_tot = sum((v - mean_y) ** 2 for v in ry)
    ss_res = sum(r * r for r in residuals)
    if ss_tot <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, 1.0 - ss_res / ss_tot))


def partial_spearman_rank(
    y: Sequence[float], x: Sequence[float], controls: Sequence[Sequence[float]]
) -> float:
    """Spearman correlation of y and x after linearly removing rank(controls)."""
    n = len(y)
    if n < 4 or not controls:
        return 0.0
    ry = fractional_ranks(y)
    rx = fractional_ranks(x)
    rz = [fractional_ranks(control) for control in controls]
    res_y = _ols_residuals(ry, rz)
    res_x = _ols_residuals(rx, rz)
    mean_y = sum(res_y) / n
    mean_x = sum(res_x) / n
    num = den_y = den_x = 0.0
    for i in range(n):
        dy = res_y[i] - mean_y
        dx = res_x[i] - mean_x
        num += dy * dx
        den_y += dy * dy
        den_x += dx * dx
    denom = math.sqrt(den_y * den_x)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def spearman_rank(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation from fractional ranks (0.0 for degenerate input)."""
    if len(a) != len(b) or len(a) < 3:
        return 0.0
    ra = fractional_ranks(a)
    rb = fractional_ranks(b)
    n = len(ra)
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    num = den_a = den_b = 0.0
    for x, y in zip(ra, rb):
        dx = x - mean_a
        dy = y - mean_b
        num += dx * dy
        den_a += dx * dx
        den_b += dy * dy
    denom = math.sqrt(den_a * den_b)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def budget_order_stability(
    scores_by_budget: Mapping[float, Mapping[str, float]],
    base_budget: float = 0.2,
    top_n: int = 3,
) -> dict[str, Any]:
    """X5 budget-fraction order stability (myTest ``runX5BudgetSensitivityStability``).

    ``scores_by_budget`` maps a keep fraction to method scores (e.g. mean
    Spearman rho).  The order of common methods at every fraction is compared
    with the order at ``base_budget`` using Spearman correlation.
    """
    budgets = sorted(float(frac) for frac in scores_by_budget
                     if isinstance(frac, (int, float)) and not isinstance(frac, bool)
                     and math.isfinite(float(frac)))
    if not budgets:
        return {"base_budget": None, "budget_percent": None, "by_budget": [],
                "mean_order_stability_rho": 1.0}
    base = float(base_budget) if float(base_budget) in budgets else budgets[0]
    common = set(scores_by_budget[budgets[0]])
    for frac in budgets[1:]:
        common &= set(scores_by_budget[frac])
    common_names = sorted(
        name for name in common
        if all(math.isfinite(float(scores_by_budget[frac][name])) for frac in budgets)
    )
    vectors: dict[float, list[float]] = {
        frac: [float(scores_by_budget[frac][name]) for name in common_names]
        for frac in budgets
    }
    base_vec = vectors[base]
    by_budget: list[dict[str, Any]] = []
    for frac in budgets:
        rho = 1.0 if frac == base else spearman_rank(base_vec, vectors[frac])
        ranked = sorted(common_names, key=lambda name: (-float(scores_by_budget[frac][name]), name))
        by_budget.append({
            "budget": frac,
            "budget_percent": round(frac * 100.0, 6),
            "spearman_order_vs_base": round(rho, 4),
            "top": ranked[:top_n],
        })
    non_base = [item["spearman_order_vs_base"] for item in by_budget if item["budget"] != base]
    mean_rho = sum(non_base) / len(non_base) if non_base else 1.0
    return {
        "base_budget": base,
        "budget_percent": round(base * 100.0, 6),
        "by_budget": by_budget,
        "mean_order_stability_rho": round(mean_rho, 4),
    }


def compare_policy_vs_random(
    policy_damages: Sequence[float],
    random_damages: Sequence[float],
    seed: int = 42,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Paired comparison of policy damage against the ``random`` baseline.

    Matches ``comparePolicyVsRandom`` in myTest commit ``84ab5b5``: positive
    ``diff_mean`` means the policy has lower damage than the random baseline;
    non-finite pairs are skipped and an empty pair list returns ``p=1``.
    """
    n_pairs = min(len(policy_damages), len(random_damages))
    diffs: list[float] = []
    for i in range(n_pairs):
        p = float(policy_damages[i])
        r = float(random_damages[i])
        if math.isfinite(p) and math.isfinite(r):
            diffs.append(r - p)
    if not diffs:
        return {
            "n": 0, "diff_mean": 0.0,
            "ci": bootstrap_ci([], B=bootstrap_resamples, seed=seed),
            "p": 1.0,
        }
    return {
        "n": len(diffs),
        "diff_mean": sum(diffs) / len(diffs),
        "ci": bootstrap_ci(diffs, B=bootstrap_resamples, seed=seed),
        "p": paired_wilcoxon_greater(diffs, [0.0] * len(diffs)),
    }


def config_fingerprint(
    model_id: str,
    *,
    semantics: str = "remove_gap",
    kl_direction: str = "kl",
    sink: int = 4,
    m: int = 100,
    m_eff: int | None = None,
    budget_percent: float | None = None,
    seed: int = 1234,
    dtype: str = "bfloat16",
    engine_version: str = "v4.6-finalToday",
) -> dict[str, Any]:
    """Compact reproducibility fingerprint (Article IV style) for a measurement."""
    short_model = model_id.split("/")[-1]
    m_part = f"m={m}" if m_eff is None else f"m={m} (eff={m_eff})"
    budget_part = "" if budget_percent is None else f" | budget={budget_percent:g}%"
    compact = (
        f"{short_model} | {semantics} | {kl_direction} | sink={sink} | {m_part}"
        f"{budget_part} | {dtype} | seed={seed}"
    )
    return {
        "model_id": model_id,
        "semantics": semantics,
        "kl_direction": kl_direction,
        "sink": int(sink),
        "m": int(m),
        "m_eff": None if m_eff is None else int(m_eff),
        "budget_percent": None if budget_percent is None else float(budget_percent),
        "seed": int(seed),
        "dtype": dtype,
        "engine_version": engine_version,
        "compact_string": compact,
    }
