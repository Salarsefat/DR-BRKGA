#!/usr/bin/env python3
"""Fault-injection replay of final test schedules.

Each VM fails as a Poisson process with its rate lambda_j; a failure aborts the running
cloudlet, which restarts from scratch after `repair` seconds.  For every final schedule
we draw `reps` replications and record the realised makespan, mean response time and
number of failures.

    python scripts/fault_injection.py --runs results/test/main_T1 \
        --instances results/instances --out results/validation --reps 200
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ralb.analysis as an  # noqa: E402
from ralb.core import CoreInstance  # noqa: E402
from ralb.instance import Instance  # noqa: E402
from ralb.problem import DEFAULT_WEIGHTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "test" / "main_T1"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--out", default=str(ROOT / "results" / "validation"))
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--repair", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=31337)
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(runs / "runs.csv")
    A = np.load(runs / "assign.npy")
    O = np.load(runs / "order.npy")
    rows = []
    cache = {}
    for k, r in enumerate(df.itertuples()):
        if r.instance not in cache:
            inst = Instance.load(Path(args.instances) / "test" / f"{r.instance}.json")
            cache[r.instance] = (inst, CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds,
                                                    DEFAULT_WEIGHTS))
        inst, core = cache[r.instance]
        seed = (args.seed * 1000003 + zlib.crc32(f"{r.instance}|{r.label}|{r.run}".encode())) & (2**63 - 1)
        sim = core.fault_sim(A[k, :inst.n], O[k, :inst.n], args.reps, args.repair, seed)
        rows.append({"instance": r.instance, "label": r.label, "run": r.run, "n": r.n,
                     "makespan_ff": r.makespan, "rt_ff": r.rt, "rel_analytic": r.rel,
                     "makespan_mc": sim[:, 0].mean(), "rt_mc": sim[:, 1].mean(),
                     "failures_mc": sim[:, 2].mean(),
                     "p_no_failure_mc": float((sim[:, 2] == 0).mean()),
                     "makespan_mc_p95": float(np.quantile(sim[:, 0], 0.95))})
    res = pd.DataFrame(rows)
    res["ms_inflation_pct"] = 100 * (res.makespan_mc / res.makespan_ff - 1)
    res.to_csv(out / "fault_injection_runs.csv", index=False)
    summ = res.groupby(["label", "instance"]).mean(numeric_only=True).groupby("label").mean()
    summ = summ[["makespan_mc", "makespan_mc_p95", "rt_mc", "failures_mc", "p_no_failure_mc",
                 "rel_analytic", "ms_inflation_pct"]]
    summ.to_csv(out / "fault_injection_summary.csv")
    tests = []
    for met in ["makespan_mc", "rt_mc", "failures_mc", "makespan_mc_p95"]:
        tab = res.pivot_table(index="instance", columns="label", values=met, aggfunc="mean")
        pw = an.pairwise_vs(tab, "DR-BRKGA", met)
        pw.insert(0, "metric", met)
        tests.append(pw)
    pd.concat(tests).to_csv(out / "fault_injection_tests.csv", index=False)
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
