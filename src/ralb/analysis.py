"""Summaries and statistical tests for experiment outputs (runs.csv files)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

HIGHER_IS_BETTER = {"util", "rel"}
METRICS = ["fitness", "makespan", "rt", "cost", "fexp", "rel", "util", "di"]


def instance_means(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """instance x label table of per-instance means over runs."""
    return df.pivot_table(index="instance", columns="label", values=metric, aggfunc="mean")


def average_ranks(tab: pd.DataFrame, metric: str) -> pd.Series:
    asc = metric not in HIGHER_IS_BETTER
    return tab.rank(axis=1, ascending=asc, method="average").mean().sort_values()


def relative_to(tab: pd.DataFrame, ref: str, metric: str) -> pd.DataFrame:
    """Per-instance percentage change of every column relative to column `ref`
    (positive = better than ref for every metric)."""
    if metric in HIGHER_IS_BETTER:
        return 100.0 * (tab.sub(tab[ref], axis=0)).div(tab[ref], axis=0)
    return 100.0 * (tab[ref].values[:, None] - tab).div(tab[ref], axis=0)


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    k = p.size
    order = np.argsort(p)
    adj = np.empty(k)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (k - r) * p[i]))
        adj[i] = running
    return adj


def a12(x, y) -> float:
    """Vargha-Delaney A12: probability that a value from x is larger than one from y
    (ties count 1/2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = stats.rankdata(np.concatenate([x, y]))
    rx = r[:x.size].sum()
    return float((rx / x.size - (x.size + 1) / 2.0) / y.size)


def friedman(tab: pd.DataFrame):
    """Friedman test over instances (rows = blocks)."""
    t = tab.dropna()
    if t.shape[1] < 3:
        return np.nan, np.nan
    st, p = stats.friedmanchisquare(*[t[c].values for c in t.columns])
    return float(st), float(p)


def pairwise_vs(tab: pd.DataFrame, target: str, metric: str) -> pd.DataFrame:
    """Wilcoxon signed-rank tests (paired by instance) of `target` against every other
    column, Holm-adjusted; 'better' counts instances where target is better."""
    rows = []
    others = [c for c in tab.columns if c != target]
    for c in others:
        d = tab[[target, c]].dropna()
        x, y = d[target].values, d[c].values
        if metric in HIGHER_IS_BETTER:
            better, worse = int(np.sum(x > y)), int(np.sum(x < y))
        else:
            better, worse = int(np.sum(x < y)), int(np.sum(x > y))
        if np.allclose(x, y):
            p = 1.0
        else:
            p = float(stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)
        rows.append({"vs": c, "n_inst": len(d), "better": better, "worse": worse, "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
    return out


def per_instance_a12(df: pd.DataFrame, target: str, other: str, metric: str) -> pd.Series:
    """A12 of target vs other per instance, oriented so that > 0.5 means target better."""
    vals = {}
    for inst, g in df.groupby("instance"):
        x = g.loc[g.label == target, metric].values
        y = g.loc[g.label == other, metric].values
        if x.size == 0 or y.size == 0:
            continue
        a = a12(x, y)
        vals[inst] = a if metric in HIGHER_IS_BETTER else 1.0 - a
    return pd.Series(vals)


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
