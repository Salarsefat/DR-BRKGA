#!/usr/bin/env python3
"""Can any schedule beat a set of comparison methods on every metric at once? (version 2)

For each test instance and each comparison set, the targets are the best per-instance
mean of the set in makespan, cost, failure exposure (minimised) and utilisation
(maximised).  A linear-programming relaxation in which tasks may be split freely among the
VMs gives the smallest failure exposure that any schedule can have while meeting the
makespan, cost and utilisation targets:

    min  sum_j lambda_j F_j
    s.t. sum_j s_j F_j = W,  0 <= F_j <= z <= MS_target,   sum_j c_j F_j <= Cost_target,
         sum_j F_j >= U_target * m * z,

where F_j is the busy time of VM j and z bounds the makespan.  Every schedule that meets
the targets is a feasible point (with z equal to its makespan), so an optimum above the
failure-exposure target, or an infeasible programme, proves that no schedule beats the
whole set on these four metrics; response time is left out, which only weakens the test.

    python scripts/feasibility_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb.instance import Instance  # noqa: E402

MET = ["makespan", "rt", "cost", "fexp", "util"]
SETS_T = ["T1", "T2", "T3", "T4", "T5"]
DECODER = ["DR-Greedy", "DR-BRKGA", "DR-GWO", "DR-PSO"]
# methods of the frozen campaign that the manuscript does not report (configs/report_v2.yaml)
EXCLUDE = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
              .get("exclude") or [])
META = [x for x in ["GA", "PSO", "ABC", "GWO", "GWO-REF", "NSGA-II"] if x not in EXCLUDE]
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
       "eleven", "twelve"]
COMP = {
    "all": (None, None),                 # title filled in main(), once the methods are known
    "meta": (", ".join(META), META),
    "list": ("RR, MCT, Min-Min, Max-Min", ["RR", "MCT", "MinMin", "MaxMin"]),
}
NAME = {"MinMin": "Min-Min", "MaxMin": "Max-Min"}


def load_runs(path):
    d = pd.read_csv(path)
    return d[~d.label.isin(EXCLUDE)]
# A comparison set with one deterministic method is never excluded: that method's own
# schedule meets its own targets.  The sets above therefore hold several methods.


def lp_min_fe(inst, ms_t=None, cost_t=None, u_t=None):
    """Smallest failure exposure of the relaxation under the targets given (None = no
    target); inf if the targets cannot be met together."""
    s, c, lam = (np.asarray(x, float) for x in (inst.s, inst.c, inst.lam))
    m, W = len(s), float(np.sum(inst.w))
    A_ub = [np.r_[np.eye(m)[j], -1.0] for j in range(m)]          # F_j - z <= 0
    b_ub = [0.0] * m
    if cost_t is not None:
        A_ub.append(np.r_[c, 0.0])
        b_ub.append(cost_t)
    if u_t is not None:
        A_ub.append(np.r_[-np.ones(m), u_t * m])
        b_ub.append(0.0)
    r = linprog(np.r_[lam, 0.0], A_ub=np.array(A_ub), b_ub=b_ub,
                A_eq=np.array([np.r_[s, 0.0]]), b_eq=[W],
                bounds=[(0, None)] * m + [(0, ms_t)], method="highs")
    return r.fun if r.status == 0 else np.inf


def main():
    runs, inst_dir = ROOT / "results" / "test", ROOT / "results" / "instances" / "test"
    rows, pairs = [], []
    # fourth comparison set, fixed by a rule: the three methods outside the framework with
    # the lowest mean fitness over all test instances
    fit = pd.concat([load_runs(runs / f"main_{s}" / "runs.csv")
                     .groupby(["instance", "label"]).fitness.mean().unstack() for s in SETS_T])
    outside = fit.drop(columns=DECODER)
    COMP["all"] = (f"All {NUM[outside.shape[1]]} methods outside the framework", None)
    top3 = outside.mean().nsmallest(3).index.tolist()
    COMP["top3"] = (", ".join(NAME.get(x, x) for x in top3), top3)
    for s in SETS_T:
        df = load_runs(runs / f"main_{s}" / "runs.csv")
        means = df.groupby(["instance", "label"])[MET].mean()
        for name, g in means.groupby(level=0):
            g = g.droplevel(0)
            inst = Instance.load(inst_dir / f"{name}.json")
            for key, (_, members) in COMP.items():
                others = g.drop(index=[x for x in DECODER if x in g.index]) if members is None \
                    else g.loc[members]
                t = {"makespan": others.makespan.min(), "cost": others.cost.min(),
                     "fexp": others.fexp.min(), "util": others.util.max()}
                fe_lp = lp_min_fe(inst, t["makespan"], t["cost"], t["util"])
                rows.append({"set": s, "instance": name, "comparison": key,
                             "lp_min_fexp": fe_lp, "target_fexp": t["fexp"],
                             "impossible": bool(fe_lp > t["fexp"] * (1 + 1e-9))})
            o = g.drop(index=[x for x in DECODER if x in g.index])
            pairs.append({"set": s, "instance": name,
                          # cheapest method's cost together with the best utilisation
                          "cost_util": bool(np.isinf(lp_min_fe(inst, cost_t=o.cost.min(),
                                                               u_t=o.util.max()))),
                          # lowest failure exposure together with the shortest makespan
                          "fexp_ms": bool(lp_min_fe(inst, ms_t=o.makespan.min())
                                          > o.fexp.min() * (1 + 1e-9)),
                          "min_cost": o.cost.idxmin(), "max_util": o.util.idxmax(),
                          "min_fexp": o.fexp.idxmin(), "min_ms": o.makespan.idxmin()})
    res, pw = pd.DataFrame(rows), pd.DataFrame(pairs)
    stats = ROOT / "results" / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    res.to_csv(stats / "feasibility.csv", index=False)
    pw.to_csv(stats / "feasibility_pairs.csv", index=False)
    V = {}
    lines = [r"\begin{tabular}{l" + "r" * (len(SETS_T) + 1) + "}", r"\toprule",
             "Comparison set & " + " & ".join(SETS_T) + r" & All \\", r"\midrule"]
    for key, (title, _) in COMP.items():
        cells = []
        for s in SETS_T + ["All"]:
            d = res[(res.comparison == key) & ((res.set == s) | (s == "All"))]
            V[f"dom.{key}.{s}"] = f"{int(d.impossible.sum())}/{len(d)}"
            V[f"dom.{key}.{s}.count"] = str(int(d.impossible.sum()))
            cells.append(V[f"dom.{key}.{s}"])
        lines.append(title + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    gen = ROOT / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "table_feasibility.tex").write_text("\n".join(lines) + "\n")
    V["dom.n"] = str(res.instance.nunique())
    V["dom.top3.names"] = COMP["top3"][0]
    V["dom.pair.cost_util"] = str(int(pw.cost_util.sum()))
    V["dom.pair.fexp_ms"] = str(int(pw.fexp_ms.sum()))
    for col in ("min_cost", "max_util", "min_fexp", "min_ms"):
        vc = pw[col].value_counts()
        V[f"dom.who.{col}"] = vc.index[0]
        V[f"dom.who.{col}.count"] = str(int(vc.iloc[0]))
    (stats / "feasibility_values.json").write_text(json.dumps(V, indent=1))
    print(res.groupby(["comparison", "set"]).impossible.agg(["sum", "size"]).unstack(0).to_string())
    print({k: v for k, v in V.items() if k.startswith("dom.pair") or k.startswith("dom.who")})


if __name__ == "__main__":
    main()
