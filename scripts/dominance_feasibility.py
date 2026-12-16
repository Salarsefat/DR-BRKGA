#!/usr/bin/env python3
"""Can any schedule beat a set of comparison methods on every metric at once?

For each test instance and each comparison set, the targets are the best per-instance
mean of the set in makespan, cost, failure exposure (minimised) and utilisation
(maximised).  A linear-programming relaxation in which tasks may be split freely among the
VMs then gives the smallest failure exposure that any schedule can have while meeting the
makespan, cost and utilisation targets:

    min  sum_j lambda_j F_j
    s.t. sum_j s_j F_j = W,  0 <= F_j <= z <= MS_target,   sum_j c_j F_j <= Cost_target,
         sum_j F_j >= U_target * m * z,

where F_j is the busy time of VM j and z bounds the makespan.  Every integer schedule that
meets the targets is a feasible point of this LP (with z equal to its makespan), so an LP
minimum above the failure-exposure target, or an infeasible LP, proves that no schedule
beats the whole set on these four metrics; response time is left out, which only weakens
the test.

The script also writes dominance_pairwise_conflicts.csv: for each test instance, whether two
targets taken from different specialists can be met at once (cheaper than Min-Min and better
utilised than Max-Min; lower failure exposure than GWO and shorter makespan than Max-Min; and
the same two pairs against GWO and GA versus GWO-REF), by the same relaxation with only those
two targets.  True means that no schedule can meet both.

    python scripts/dominance_feasibility.py --runs results/test --instances results/instances
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb.instance import Instance  # noqa: E402

MET = ["makespan", "rt", "cost", "fexp", "util"]
DECODER = ["DR-BRKGA", "DR-GWO", "DR-PSO", "DR-BRKGA-RC"]
SETS = {
    "all other methods": None,
    "metaheuristics": ["GA", "PSO", "ABC", "GWO", "GWO-REF"],
    "reference comparison set": ["ABC", "PSO", "GA", "GWO-REF"],
    "GWO-REF": ["GWO-REF"],
}


def lp_min_fe(inst, ms_t=None, cost_t=None, u_t=None):
    """Smallest failure exposure of the relaxation under the targets given (None = no target);
    inf if the targets cannot be met together."""
    s, c, lam = (np.asarray(x, float) for x in (inst.s, inst.c, inst.lam))
    m, W = len(s), float(np.sum(inst.w))
    A_ub = [np.r_[np.eye(m)[j], -1.0] for j in range(m)]          # F_j - z <= 0
    b_ub = [0.0] * m
    if cost_t is not None:
        A_ub.append(np.r_[c, 0.0]); b_ub.append(cost_t)            # cost target
    if u_t is not None:
        A_ub.append(np.r_[-np.ones(m), u_t * m]); b_ub.append(0.0) # utilisation target
    r = linprog(np.r_[lam, 0.0], A_ub=np.array(A_ub), b_ub=b_ub,
                A_eq=np.array([np.r_[s, 0.0]]), b_eq=[W],
                bounds=[(0, None)] * m + [(0, ms_t)], method="highs")
    return r.fun if r.status == 0 else np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "test"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--experiments", nargs="+", default=["main_T1", "main_T2", "main_T3", "main_T4"])
    ap.add_argument("--phase", default="test", help="instance subfolder (test or test2)")
    ap.add_argument("--out", default=str(ROOT / "results" / "stats"))
    args = ap.parse_args()
    rows, pairs = [], []
    for ex in args.experiments:
        df = pd.read_csv(Path(args.runs) / ex / "runs.csv")
        means = df.groupby(["instance", "label"])[MET].mean()
        for name, g in means.groupby(level=0):
            g = g.droplevel(0)
            inst = Instance.load(Path(args.instances) / args.phase / f"{name}.json")
            for sname, members in SETS.items():
                others = g.drop(index=[x for x in DECODER if x in g.index]) if members is None \
                    else g.loc[[x for x in members if x in g.index]]
                t = {"makespan": others.makespan.min(), "cost": others.cost.min(),
                     "fexp": others.fexp.min(), "util": others.util.max()}
                fe_lp = lp_min_fe(inst, t["makespan"], t["cost"], t["util"])
                rows.append({"experiment": ex, "instance": name, "comparison_set": sname,
                             "lp_min_fexp": fe_lp, "target_fexp": t["fexp"],
                             "impossible": bool(fe_lp > t["fexp"] * (1 + 1e-9))})
            # pairs of targets from different specialists (True = cannot be met together)
            pairs.append({
                "set": ex.replace("main_", ""),
                "cost<MinMin & util>MaxMin": bool(np.isinf(lp_min_fe(
                    inst, cost_t=g.loc["MinMin", "cost"], u_t=g.loc["MaxMin", "util"]))),
                "fexp<GWO & makespan<MaxMin": bool(lp_min_fe(inst, ms_t=g.loc["MaxMin", "makespan"])
                                                   > g.loc["GWO", "fexp"] * (1 + 1e-9)),
                "cost<GWO & util>GWO-REF": bool(np.isinf(lp_min_fe(
                    inst, cost_t=g.loc["GWO", "cost"], u_t=g.loc["GWO-REF", "util"]))),
                "fexp<GA & makespan<GWO-REF": bool(lp_min_fe(inst, ms_t=g.loc["GWO-REF", "makespan"])
                                                   > g.loc["GA", "fexp"] * (1 + 1e-9)),
            })
    res = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "dominance_feasibility.csv", index=False)
    summ = res.groupby(["comparison_set", "experiment"]).agg(
        instances=("instance", "size"), impossible=("impossible", "sum")).reset_index()
    summ.to_csv(out / "dominance_feasibility_summary.csv", index=False)
    print(summ.to_string(index=False))
    pw = pd.DataFrame(pairs)
    pw.to_csv(out / "dominance_pairwise_conflicts.csv", index=False)
    print(pw.drop(columns="set").sum().to_string())


if __name__ == "__main__":
    main()
