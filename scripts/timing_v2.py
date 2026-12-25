#!/usr/bin/env python3
"""Wall-clock time per run of every frozen method, measured on an otherwise idle machine.

    python scripts/timing_v2.py   # -> results/stats/timing.csv, timing_runs.csv, timing_values.json

The run times stored with the test results were measured while two worker processes and
other jobs shared two cores.  This script re-runs each method of the `main` group on the
first instance of six sizes, one run at a time, and reports the median over the runs.
Runs of a few milliseconds vary by a factor of two from one run to the next on a shared
virtual machine, so the number of runs depends on their length: 11 for runs shorter than
0.25 s, 5 below 3 s, 3 above.  Stochastic methods use the seeds of the test phase (runs
0, 1, ...), so the schedules are those of the test results.  Every single run is written
to timing_runs.csv.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb import algorithms  # noqa: E402
from ralb.instance import Instance  # noqa: E402
from ralb.problem import Problem  # noqa: E402
from ralb.runner import job_seed  # noqa: E402

INSTANCES = ["T1_u_n0020_k00", "T1_u_n0080_k00", "T4_u_n0200_k00", "T4_u_n1000_k00",
             "T5_u_n2000_k00", "T5_u_n5000_k00"]


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "experiments_v2.yaml").read_text())
    algos = yaml.safe_load((ROOT / "configs" / "algorithms_v2.yaml").read_text())["main"]
    # methods of the frozen campaign that the manuscript does not report are not timed
    exclude = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
                  .get("exclude") or [])
    algos = [a for a in algos if a["label"] not in exclude]
    rows, single = [], []
    for name in INSTANCES:
        inst = Instance.load(ROOT / "results" / "instances" / "test" / f"{name}.json")
        for a in algos:
            stoch = getattr(algorithms.REGISTRY[a["kind"]], "stochastic", True)
            ts = []
            while True:
                r = len(ts)
                algo = algorithms.make(a["kind"], a.get("params"))
                seq = a.get("sequencing") or getattr(algo, "sequencing", "fcfs")
                prob = Problem(inst, cfg["weights"], seq, cfg["budget"])
                rng = np.random.default_rng(job_seed(cfg["base_seed"], inst.name, a["label"],
                                                     r if stoch else 0))
                t0 = time.perf_counter()
                algo.run(prob, rng)
                ts.append(time.perf_counter() - t0)
                single.append({"instance": name, "n": inst.n, "m": inst.m, "label": a["label"],
                               "run": r, "wall_s": ts[-1]})
                if len(ts) >= (11 if ts[0] < 0.25 else 5 if ts[0] < 3 else 3):
                    break
            rows.append({"instance": name, "n": inst.n, "m": inst.m, "label": a["label"],
                         "wall_s": float(np.median(ts)), "min_s": float(min(ts)),
                         "max_s": float(max(ts)), "runs": len(ts)})
            print(f"{name} {a['label']:10s} median {np.median(ts):8.4f} s  "
                  f"[{min(ts):.4f}, {max(ts):.4f}]  {len(ts)} runs", flush=True)
    res = pd.DataFrame(rows)
    stats = ROOT / "results" / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    res.to_csv(stats / "timing.csv", index=False)
    pd.DataFrame(single).to_csv(stats / "timing_runs.csv", index=False)
    V = {}
    for r in res.itertuples():
        w = r.wall_s
        V[f"time.{r.n}.{r.label}"] = (f"{1000 * w:.2f}~ms" if w < 0.000995 else
                                      f"{1000 * w:.1f}~ms" if w < 0.00995 else
                                      f"{1000 * w:.0f}~ms" if w < 0.0995 else
                                      f"{w:.2f}~s" if w < 9.95 else f"{w:.1f}~s")
    # run time of the primary method relative to every other method
    primary = yaml.safe_load((ROOT / "configs" / "algorithms_v2.yaml").read_text())["primary"]
    piv = res.pivot(index="n", columns="label", values="wall_s")
    for n in piv.index:
        for lab in piv.columns:
            if lab != primary:
                q = piv.loc[n, primary] / piv.loc[n, lab]
                # two significant digits: the short runs are not measured more precisely
                V[f"time.ratio.{n}.{lab}"] = ("%.1f" % q if q < 9.95 else "%.0f" % q if q < 99.5
                                              else f"{10 * round(q / 10):,.0f}")
    V["time.max"] = "%.1f" % res.wall_s.max()
    V["time.max.label"] = res.loc[res.wall_s.idxmax(), "label"]
    V["time.runs.min"], V["time.runs.max"] = str(int(res.runs.min())), str(int(res.runs.max()))
    # which metaheuristics take less time than the seeds alone (DR-Greedy), per size
    meta = [a["label"] for a in algos if a["label"] != "DR-Greedy"
            and getattr(algorithms.REGISTRY[a["kind"]], "stochastic", True)]
    for n in piv.index:
        faster = [lab for lab in meta if piv.loc[n, lab] < piv.loc[n, "DR-Greedy"]]
        V[f"time.faster.greedy.{n}"] = ", ".join(faster) if faster else "none"
    (stats / "timing_values.json").write_text(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
