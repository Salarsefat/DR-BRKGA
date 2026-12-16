#!/usr/bin/env python3
"""Replay final test schedules in CloudSim Plus 8.0.0 and compare with the analytic
evaluator used during optimisation.

    python scripts/validate_cloudsim.py --runs results/test/main_T1 \
        --instances results/instances --out results/validation

Two replays are made: native time units (stock CloudSim Plus, which never schedules
the next processing update less than 0.01 s ahead) and a 10^6 time scaling (cloudlet
lengths x 10^6, reported times / 10^6), which removes that granularity artefact.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb.cloudsim import run_replay, write_replay_file  # noqa: E402
from ralb.instance import Instance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "test" / "main_T1"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--out", default=str(ROOT / "results" / "validation"))
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 1000000])
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(runs / "runs.csv")
    A = np.load(runs / "assign.npy")
    O = np.load(runs / "order.npy")
    df["sid"] = [f"s{k}" for k in range(len(df))]
    items = []
    for name, g in df.groupby("instance", sort=False):
        inst = Instance.load(Path(args.instances) / "test" / f"{name}.json")
        sch = [(r.sid, A[k, :inst.n], O[k, :inst.n]) for k, r in zip(g.index, g.itertuples())]
        items.append((inst, sch))
    inp = out / "replay_input.txt"
    write_replay_file(inp, items)
    res = {}
    for sc in args.scales:
        t0 = time.time()
        cs = run_replay(inp, out / f"replay_scale{sc}.csv", scale=sc)
        print(f"scale {sc}: {len(cs)} schedules replayed in {time.time() - t0:.0f}s", flush=True)
        res[sc] = cs.set_index("id")
    comp = df[["sid", "instance", "label", "run", "n", "makespan", "rt"]].copy()
    rows = []
    for sc, cs in res.items():
        comp[f"ms_cs_{sc}"] = cs.loc[comp.sid, "makespan"].values
        comp[f"rt_cs_{sc}"] = cs.loc[comp.sid, "mean_rt"].values
        comp[f"done_{sc}"] = cs.loc[comp.sid, "n_finished"].values
        dms = comp[f"ms_cs_{sc}"] - comp.makespan
        drt = comp[f"rt_cs_{sc}"] - comp.rt
        rel_ms = 100 * dms / comp.makespan
        rel_rt = 100 * drt / comp.rt
        # do instance-level method rankings (by mean makespan) change?
        a = comp.groupby(["instance", "label"]).makespan.mean().unstack()
        b = comp.groupby(["instance", "label"])[f"ms_cs_{sc}"].mean().unstack()
        taus = [stats.kendalltau(a.loc[i], b.loc[i]).statistic for i in a.index]
        rows.append({"scale": sc, "schedules": len(comp),
                     "all_finished": bool((comp[f"done_{sc}"] == comp.n).all()),
                     "max_abs_dms_s": float(dms.abs().max()), "max_abs_drt_s": float(drt.abs().max()),
                     "median_rel_dms_pct": float(rel_ms.median()), "max_rel_dms_pct": float(rel_ms.max()),
                     "median_rel_drt_pct": float(rel_rt.median()), "max_rel_drt_pct": float(rel_rt.max()),
                     "kendall_tau_ms_min": float(np.nanmin(taus)),
                     "kendall_tau_ms_mean": float(np.nanmean(taus))})
    comp.to_csv(out / "cloudsim_comparison.csv", index=False)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "cloudsim_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
