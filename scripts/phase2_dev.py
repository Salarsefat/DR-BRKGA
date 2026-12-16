#!/usr/bin/env python3
"""Second study phase on the development instances: can a variant of the decoder-based
method beat the rebuilt reference (GWO-REF) in every metric?

1. P0: every frozen method of configs/algorithms_final.yaml on the 10 development
   instances (10 runs, base seed 424242).
2. P1: every variant of configs/phase2_variants.yaml with the same seeds.  For each
   variant: geometric-mean ratio to GWO-REF per metric, paired t statistic of the log-ratio
   over the instances (positive = better than GWO-REF), number of instances on which it
   is better than GWO-REF in all five metrics, and (method, metric) pairs won against
   the 12 frozen methods.
3. P2 (oracle diagnostic): the refinement stage is told GWO-REF's mean metrics on each
   instance (with margins of 0.1 % for makespan and response time, 0.05 % for cost,
   0.5 % for failure exposure and 0.1 % for utilisation) and searches for a schedule that
   beats all of them, with 404 or 4,040 refinement evaluations after a 606-evaluation
   DR-BRKGA stage; 5 runs per instance.  This is not a method (it knows the competitor's
   results); it measures how often such schedules can be found at all.

    python scripts/phase2_dev.py            # about 3 minutes on two cores
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb import runner  # noqa: E402
from ralb.algorithms.refine import RKGAAnchor  # noqa: E402
from ralb.instance import Instance  # noqa: E402
from ralb.problem import Problem  # noqa: E402

MET = ["makespan", "rt", "cost", "fexp", "util"]
SEED = 424242


def summarise(df_v, base_means, ref):
    nm = df_v.groupby("instance")[MET].mean()
    lr = np.log(nm / ref)
    lr["util"] = -lr["util"]                      # sign: negative = better than GWO-REF
    out = {f"ratio_{m}": float(np.exp(np.log(nm[m] / ref[m]).mean())) for m in MET}
    for m in MET:
        out[f"t_{m}"] = float(-lr[m].mean() / (lr[m].std(ddof=1) / np.sqrt(len(lr))))
    out["weakest_t"] = min(out[f"t_{m}"] for m in MET)
    better_all = ((nm.makespan < ref.makespan) & (nm.rt < ref.rt) & (nm.cost < ref.cost)
                  & (nm.fexp < ref.fexp) & (nm.util > ref.util))
    out["instances_better_in_all"] = int(better_all.sum())
    pairs = total = 0
    for lab in base_means.index.get_level_values(1).unique():
        b = base_means.xs(lab, level=1)
        for m in MET:
            win = (nm[m] > b[m]) if m == "util" else (nm[m] < b[m])
            pairs += int(win.sum())
            total += len(win)
    out["pairs_won"] = pairs
    out["pairs_total"] = total
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--out", default=str(ROOT / "results" / "dev2"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    dev = sorted(str(p) for p in (Path(args.instances) / "dev").glob("*.json"))
    algos = yaml.safe_load((ROOT / "configs" / "algorithms_final.yaml").read_text())["algorithms"]
    jobs = runner.build_jobs(dev, algos, runs=10, base_seed=SEED)
    base = runner.run_experiment(jobs, out / "P0_baselines", workers=args.workers,
                                 meta={"stage": "P0_baselines", "algos": algos, "runs": 10,
                                       "budget": 1010})
    base_means = base.groupby(["instance", "label"])[MET].mean()
    ref = base_means.xs("GWO-REF", level=1)
    variants = yaml.safe_load((ROOT / "configs" / "phase2_variants.yaml").read_text())["variants"]
    jobs = runner.build_jobs(dev, variants, runs=10, base_seed=SEED)
    var = runner.run_experiment(jobs, out / "P1_variants", workers=args.workers,
                                meta={"stage": "P1_variants", "algos": variants, "runs": 10,
                                      "budget": 1010})
    rows = [{"variant": v["label"], **summarise(var[var.label == v["label"]], base_means, ref)}
            for v in variants]
    summ = pd.DataFrame(rows).sort_values("weakest_t", ascending=False)
    summ.to_csv(out / "P1_summary.csv", index=False)
    print(summ[["variant", "weakest_t", "instances_better_in_all", "pairs_won"]
               + [f"ratio_{m}" for m in MET]].round(4).to_string(index=False))
    # P2: oracle diagnostic
    margin = np.array([0.999, 0.999, 0.9995, 0.995, 1.001])
    orows = []
    for p in dev:
        inst = Instance.load(p)
        t = ref.loc[inst.name]
        target = np.array([t.makespan, t.rt, t.cost, t.fexp, t.util]) * margin
        for extra in (404, 4040):
            for r in range(5):
                prob = Problem(inst, (0.2,) * 5, "spt", budget=606 + extra)
                alg = RKGAAnchor(n_elite=3, n_mut=2, rho=0.8, cr_frac=extra / (606 + extra))
                rng = np.random.default_rng(1000 + r)
                alg._anchor = target
                alg._run_rk(prob, rng, int(round(alg.cr_frac * prob.budget)))
                alg._toward_anchor(prob, rng, prob.remaining())
                _, met = prob.best_metrics()
                d = RKGAAnchor._shortfall(met, target)
                orows.append({"instance": inst.name, "refinement_evals": extra, "run": r,
                              "beats_all_targets": bool(d == 0), "shortfall": d})
    orc = pd.DataFrame(orows)
    orc.to_csv(out / "P2_oracle.csv", index=False)
    print(orc.groupby(["instance", "refinement_evals"]).beats_all_targets.sum().unstack().to_string())


if __name__ == "__main__":
    main()
