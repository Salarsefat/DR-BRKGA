"""Helpers used by the development-phase cells (see experiments/EXPERIMENT_LOG.md)."""
from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

import ralb.analysis as an  # noqa: E402
import ralb.runner as rr  # noqa: E402


def dev_instances(inst_root="runs/instances"):
    return sorted(glob.glob(f"{inst_root}/dev/*.json"))


def dev_run(name, algos, runs=10, base_seed=777, budget=1010, weights=(0.2,) * 5,
            sequencing=None, workers=2, fitness="v2", out_root="runs/dev",
            inst_root="runs/instances"):
    jobs = rr.build_jobs(dev_instances(inst_root), algos, runs, base_seed, budget=budget,
                         weights=weights, sequencing=sequencing, fitness=fitness)
    t0 = time.time()
    df = rr.run_experiment(jobs, f"{out_root}/{name}", workers=workers,
                           meta={"stage": name, "algos": algos, "runs": runs, "budget": budget,
                                 "weights": list(weights), "fitness": fitness})
    print(f"[{name}] {len(jobs)} jobs in {time.time() - t0:.1f}s")
    return df


def summary(df, metric="fitness", ref=None, show=True, digits=4):
    tab = an.instance_means(df, metric)
    rk = an.average_ranks(tab, metric)
    out = pd.DataFrame({"avg_rank": rk, "mean_" + metric: tab.mean()[rk.index]})
    if ref is not None:
        out["pct_vs_" + ref] = an.relative_to(tab, ref, metric).mean()[rk.index]
    if show:
        print(out.round(digits).to_string())
    return out


def metric_table(df, labels=None, metrics=("ms_ratio", "rt_ratio", "cost_ratio", "fexp_ratio",
                                           "util", "rel"), show=True, digits=4):
    rows = {m: an.instance_means(df, m).mean() for m in metrics}
    out = pd.DataFrame(rows)
    if labels is not None:
        out = out.loc[[l for l in labels if l in out.index]]
    if show:
        print(out.round(digits).to_string())
    return out
