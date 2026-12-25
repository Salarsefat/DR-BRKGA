#!/usr/bin/env python3
"""Fault-injection replay of the final schedules of a main experiment (version 2).

Each VM fails as a Poisson process with its rate lambda_j; a failure aborts the running
cloudlet, which restarts from scratch on the same VM (no repair delay).  Every final
schedule is replayed `reps` times; the realised makespan, mean response time and number
of failures are recorded.

    python scripts/fault_injection_v2.py                 # main_T1 -> results/validation
    python scripts/fault_injection_v2.py --reuse         # summary from the stored replays

fault_injection_runs.csv holds the replays of every schedule of the experiment.  The
summary, the tests and the values for the manuscript leave out the methods listed in
configs/report_v2.yaml; the Holm correction is over the reported comparisons.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ralb.analysis as an  # noqa: E402
from ralb.core import CoreInstance  # noqa: E402
from ralb.instance import Instance  # noqa: E402
from ralb.problem import DEFAULT_WEIGHTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "test" / "main_T1"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances" / "test"))
    ap.add_argument("--out", default=str(ROOT / "results" / "validation"))
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--repair", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=31337)
    ap.add_argument("--reuse", action="store_true",
                    help="summarise the stored fault_injection_runs.csv instead of replaying")
    args = ap.parse_args()
    primary = yaml.safe_load((ROOT / "configs" / "algorithms_v2.yaml").read_text())["primary"]
    exclude = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
                  .get("exclude") or [])
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(runs / "runs.csv")
    rows, cache = [], {}
    if args.reuse:
        df = df.iloc[0:0]
    else:
        A, O = np.load(runs / "assign.npy"), np.load(runs / "order.npy")
    for k, r in enumerate(df.itertuples()):
        if r.instance not in cache:
            inst = Instance.load(Path(args.instances) / f"{r.instance}.json")
            cache[r.instance] = (inst, CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds,
                                                    DEFAULT_WEIGHTS))
        inst, core = cache[r.instance]
        seed = (args.seed * 1000003
                + zlib.crc32(f"{r.instance}|{r.label}|{r.run}".encode())) & (2**63 - 1)
        sim = core.fault_sim(A[k, :inst.n], O[k, :inst.n], args.reps, args.repair, seed)
        rows.append({"instance": r.instance, "label": r.label, "run": r.run, "n": r.n,
                     "makespan_ff": r.makespan, "rt_ff": r.rt, "rel_analytic": r.rel,
                     "makespan_mc": sim[:, 0].mean(), "rt_mc": sim[:, 1].mean(),
                     "failures_mc": sim[:, 2].mean(),
                     "p_no_failure_mc": float((sim[:, 2] == 0).mean()),
                     "makespan_mc_p95": float(np.quantile(sim[:, 0], 0.95))})
    if args.reuse:
        res = pd.read_csv(out / "fault_injection_runs.csv")
    else:
        res = pd.DataFrame(rows)
        res["ms_inflation_pct"] = 100 * (res.makespan_mc / res.makespan_ff - 1)
        res.to_csv(out / "fault_injection_runs.csv", index=False)
    res = res[~res.label.isin(exclude)]          # reported methods only, from here on
    cols = ["makespan_mc", "makespan_mc_p95", "rt_mc", "failures_mc", "p_no_failure_mc",
            "rel_analytic", "ms_inflation_pct"]
    summ = res.groupby(["label", "instance"]).mean(numeric_only=True).groupby("label").mean()[cols]
    summ.to_csv(out / "fault_injection_summary.csv")
    tests = []
    for met in ["makespan_mc", "rt_mc", "failures_mc", "makespan_mc_p95"]:
        tab = res.pivot_table(index="instance", columns="label", values=met, aggfunc="mean")
        pw = an.pairwise_vs(tab, primary, met)
        pw.insert(0, "metric", met)
        tests.append(pw)
    tests = pd.concat(tests)
    tests.to_csv(out / "fault_injection_tests.csv", index=False)
    print(summ.round(4).to_string())

    V = {"fi.reps": str(args.reps), "fi.n": f"{len(res):,}", "fi.inst": str(res.instance.nunique())}
    for lab, r in summ.iterrows():
        V[f"fi.fail.{lab}"] = f"{r.failures_mc:.4f}"
        V[f"fi.ms.{lab}"] = f"{r.makespan_mc:.2f}"
        V[f"fi.p95.{lab}"] = f"{r.makespan_mc_p95:.2f}"
        V[f"fi.rt.{lab}"] = f"{r.rt_mc:.2f}"
        V[f"fi.pnf.{lab}"] = f"{r.p_no_failure_mc:.4f}"
        V[f"fi.rel.{lab}"] = f"{r.rel_analytic:.4f}"
        V[f"fi.infl.{lab}"] = f"{r.ms_inflation_pct:.2f}"
    for r in tests.itertuples():
        key = {"makespan_mc": "ms", "rt_mc": "rt", "failures_mc": "fail",
               "makespan_mc_p95": "p95"}[r.metric]
        V[f"fi.wl.{key}.{r.vs}"] = f"{int(r.better)}/{int(r.worse)}"
        V[f"fi.win.{key}.{r.vs}"] = str(int(r.better))
        V[f"fi.loss.{key}.{r.vs}"] = str(int(r.worse))
        V[f"fi.p.{key}.{r.vs}"] = ("$<10^{-4}$" if r.p_holm < 1e-4 else
                                   f"{r.p_holm:.4f}" if r.p_holm < 0.01 else f"{r.p_holm:.3f}")
    # largest difference between the simulated and the analytic no-failure probability
    by = res.groupby("label")[["p_no_failure_mc", "rel_analytic"]].mean()
    V["fi.maxdev"] = f"{(by.p_no_failure_mc - by.rel_analytic).abs().max():.4f}"
    stats = ROOT / "results" / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    (stats / "fault_injection_values.json").write_text(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
