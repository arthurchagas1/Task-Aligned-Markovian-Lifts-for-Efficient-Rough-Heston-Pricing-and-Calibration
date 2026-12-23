"""Error metrics, bootstrap confidence intervals and paired significance tests
for statistically-safe method comparisons."""
from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def mae(a, b):
    return float(np.nanmean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def max_err(a, b):
    return float(np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def bootstrap_ci(values, stat="mean", n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for a summary statistic of `values`."""
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    fn = {"mean": np.mean, "median": np.median}[stat]
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    bs = fn(v[idx], axis=1)
    lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(fn(v)), float(lo), float(hi)


def paired_comparison(err_a, err_b, name_a="A", name_b="B"):
    """Paired comparison of two methods' per-config errors (lower=better).
    Returns Wilcoxon signed-rank p, sign-test win rate, median error ratio b/a
    and its bootstrap CI. `a` is the proposed method, `b` the baseline."""
    a = np.asarray(err_a, float); b = np.asarray(err_b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    try:
        w_stat, w_p = stats.wilcoxon(a, b, alternative="less")   # H1: a < b
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    wins = float(np.mean(a < b))
    ratio = b / np.maximum(a, 1e-30)
    med_ratio, lo, hi = bootstrap_ci(ratio, "median")
    return {
        "n": n, "wilcoxon_p": float(w_p), "win_rate_a_better": wins,
        "median_speedup_x": med_ratio, "speedup_ci_lo": lo, "speedup_ci_hi": hi,
        "median_err_a": float(np.median(a)), "median_err_b": float(np.median(b)),
    }


def holm_bonferroni(pvals):
    """Holm-Bonferroni adjusted p-values (control FWER over multiple comparisons)."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def factors_to_reach(errors_by_m, m_values, target):
    """Smallest m whose error <= target (linear interp in log-error vs m)."""
    e = np.asarray(errors_by_m, float); m = np.asarray(m_values, float)
    below = np.where(e <= target)[0]
    if len(below) == 0:
        return np.nan
    return float(m[below[0]])
