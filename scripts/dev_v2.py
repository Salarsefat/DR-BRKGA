#!/usr/bin/env python3
"""Version-2 design stages (development and validation data only).

Each stage runs a list of labelled configurations on the 10 development instances and,
with ``--valid``, on a fixed subset of the validation suite (the 145 instances of the
version-1 test campaign, legacy_v1/results/instances/test), under one or several weight
vectors.  Raw outputs go to results/dev3/<stage>/<weights>/runs.csv, a summary table to
results/dev3/<stage>/summary.csv and, for the tuning stages, the selected configuration
of every method to results/dev3/<stage>/selected.json.  Nothing here touches the
version-2 test suite.

Selection rule (fixed before stages E3-E5 were run): for every method, the configuration
with the lowest mean relative gap of its per-instance mean fitness to the best fitness
known for that instance and weight vector (best over all runs of all version-2 design
stages), averaged over the instances and then over the six weight vectors.

    python scripts/dev_v2.py E1            # decoder score, load guard and seeds
    python scripts/dev_v2.py E2            # trade-off genes and re-linearised seeds
    python scripts/dev_v2.py E3            # decoder settings of the version-2 framework
    python scripts/dev_v2.py E4            # equal-effort grids of the three searchers
    python scripts/dev_v2.py E5            # equal-effort grids of the baselines with SPT
    python scripts/dev_v2.py E6            # equal-effort grid of NSGA-II with SPT
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ralb.analysis as an  # noqa: E402
import ralb.runner as rr  # noqa: E402

OUT = ROOT / "results" / "dev3"
WEIGHTS = {
    "equal": [0.2, 0.2, 0.2, 0.2, 0.2],
    "w_ms": [0.6, 0.1, 0.1, 0.1, 0.1],
    "w_rt": [0.1, 0.6, 0.1, 0.1, 0.1],
    "w_cost": [0.1, 0.1, 0.6, 0.1, 0.1],
    "w_fe": [0.1, 0.1, 0.1, 0.6, 0.1],
    "w_util": [0.1, 0.1, 0.1, 0.1, 0.6],
}
# searcher settings selected in version 1 (stage D5), used until stage E4 re-tunes them
BRKGA = {"n_elite": 3, "n_mut": 2, "rho": 0.8, "ls_frac": 0.4}
GA = {"pc": 1.0, "pm_scale": 2.0, "replacement": "plus", "tour": 4}
REF = {"c_fixed": 1.49445, "writeback": True, "alpha": 1, "beta": 1, "gamma": 1, "maxtt": 4.0}
# version-2 decoder: trade-off genes, guard-free band, three threshold seeds
DECODER_V2 = {"mode": 4, "g_off": 0.8, "n_seeds": 3}


def grid(kind, prefix, base, **axes):
    """Cartesian product of parameter axes; 'exponents' and 'c1c2' expand as in stage D5."""
    out = []
    keys = list(axes)
    for vals in itertools.product(*[axes[k] for k in keys]):
        p = dict(base)
        for k, v in zip(keys, vals):
            if k == "c1c2":
                p["c1"] = p["c2"] = v
            elif k == "exponents":
                p["alpha"], p["beta"], p["gamma"] = v
            elif k == "chunk_kick":
                p["ls_chunk"], p["kick"] = v
            else:
                p[k] = v
        label = prefix + "|" + ",".join(f"{k}={v}" for k, v in zip(keys, vals))
        out.append({"label": label, "kind": kind, "params": p})
    return out


def selected(stage):
    return json.loads((OUT / stage / "selected.json").read_text())


# ------------------------------------------------------------------ stages
def stage_E1():
    """Decoder score (mode 1 = version 1, mode 3 = exact first-order expansion), load
    guard (theta in [1, 1.5]; guard-free band above g_off; no guard) and seeds."""
    v = [
        {"label": "A0 v1 frozen", "kind": "DR-BRKGA", "params": dict(BRKGA)},
        {"label": "A1 mode3", "kind": "DR-BRKGA", "params": dict(BRKGA, mode=3)},
        {"label": "A2 goff", "kind": "DR-BRKGA", "params": dict(BRKGA, g_off=0.8, n_seeds=3)},
        {"label": "A3 mode3+goff", "kind": "DR-BRKGA",
         "params": dict(BRKGA, mode=3, g_off=0.8, n_seeds=3)},
        {"label": "A4 mode3 noguard", "kind": "DR-BRKGA",
         "params": dict(BRKGA, mode=3, guard=False)},
        {"label": "A5 mode1 noguard", "kind": "DR-BRKGA", "params": dict(BRKGA, guard=False)},
        {"label": "G0 greedy v1", "kind": "DR-Greedy", "params": {}},
        {"label": "G3 greedy mode3+goff", "kind": "DR-Greedy",
         "params": {"mode": 3, "g_off": 0.8, "n_seeds": 3}},
        {"label": "GA+SPT", "kind": "GA", "params": dict(GA), "sequencing": "spt"},
        {"label": "GWO-REF+SPT", "kind": "GWO-REF", "params": dict(REF), "sequencing": "spt"},
        {"label": "HeurLS", "kind": "HeurLS", "params": {}},
        {"label": "MinMin+SPT", "kind": "MinMin", "sequencing": "spt"},
        {"label": "MaxMin+SPT", "kind": "MaxMin", "sequencing": "spt"},
        {"label": "MCT+SPT", "kind": "MCT", "sequencing": "spt"},
    ]
    return v, list(WEIGHTS), False


def stage_E2():
    """Trade-off genes (decoder mode 4): five more keys rescale the first-order
    coefficients of the marginal score; seeds re-linearised around the best seed."""
    V2 = dict(BRKGA, **DECODER_V2)
    v = [
        {"label": "A0 v1 frozen", "kind": "DR-BRKGA", "params": dict(BRKGA)},
        {"label": "A2 goff", "kind": "DR-BRKGA", "params": dict(BRKGA, g_off=0.8, n_seeds=3)},
        {"label": "B1 genes", "kind": "DR-BRKGA", "params": dict(V2)},
        {"label": "B2 genes+relin2", "kind": "DR-BRKGA", "params": dict(V2, n_relin=2)},
        {"label": "B3 genes+relin2 M2", "kind": "DR-BRKGA",
         "params": dict(V2, n_relin=2, mu_range=2.0)},
        {"label": "B4 genes+relin2 M8", "kind": "DR-BRKGA",
         "params": dict(V2, n_relin=2, mu_range=8.0)},
        {"label": "B5 genes+relin2 no seed_u", "kind": "DR-BRKGA",
         "params": dict(V2, n_relin=2, seed_u=False)},
        {"label": "B6 genes+relin4", "kind": "DR-BRKGA", "params": dict(V2, n_relin=4)},
        {"label": "G0 greedy v1", "kind": "DR-Greedy", "params": {}},
        {"label": "G4 greedy v2 relin2", "kind": "DR-Greedy",
         "params": dict(DECODER_V2, n_relin=2)},
        {"label": "G5 greedy v2 relin4", "kind": "DR-Greedy",
         "params": dict(DECODER_V2, n_relin=4)},
        {"label": "HeurLS", "kind": "HeurLS", "params": {}},
    ]
    return v, list(WEIGHTS), False


def stage_E3():
    """Decoder settings of the version-2 framework (searcher settings of version 1):
    range of the trade-off multipliers and number of re-linearised seeds."""
    v = grid("DR-BRKGA", "DR-BRKGA", dict(BRKGA, **DECODER_V2),
             mu_range=[4.0, 8.0, 16.0], n_relin=[1, 2, 3])
    return v, list(WEIGHTS), True


def stage_E4():
    """Equal-effort grids (12 configurations each) of the three searchers inside the
    version-2 framework, with the decoder settings selected in stage E3."""
    dec = dict(DECODER_V2, **{k: selected("E3")["DR-BRKGA"]["params"][k]
                              for k in ("mu_range", "n_relin")})
    v = grid("DR-BRKGA", "DR-BRKGA", dict(dec, n_mut=2),
             n_elite=[2, 3], rho=[0.7, 0.8], ls_frac=[0.2, 0.4, 0.6])
    v += grid("DR-PSO", "DR-PSO", dict(dec, c1=1.49445, c2=1.49445),
              w=[0.4, 0.729], vmax=[0.2, 0.5], ls_frac=[0.2, 0.4, 0.6])
    v += grid("DR-GWO", "DR-GWO", dict(dec),
              stall=[0, 10], a_power=[1.0, 2.0], ls_frac=[0.2, 0.4, 0.6])
    return v, list(WEIGHTS), True


def stage_E5():
    """Equal-effort grids of the conventional metaheuristics with shortest-first
    sequencing (the grids of stage D5) and of the decoder-free local search."""
    g = yaml.safe_load((ROOT / "configs" / "tuning_grids.yaml").read_text())
    v = []
    for kind in ("GA", "PSO", "ABC", "GWO", "GWO-REF"):
        for a in grid(kind, kind + "+SPT", {}, **g[kind]):
            a["sequencing"] = "spt"
            v.append(a)
    v += grid("HeurLS", "HeurLS", {}, p_swap=[0.1, 0.3, 0.5], p_bott=[0.5, 0.8],
              chunk_kick=[(0, 0), (50, 3), (100, 3)])
    return v, list(WEIGHTS), True


def stage_E6():
    """Equal-effort grid (12 configurations) of NSGA-II with shortest-first sequencing."""
    v = grid("NSGA-II", "NSGA-II+SPT", {}, pop=[10, 20, 50], pc=[0.9, 1.0],
             pm_scale=[1.0, 2.0])
    for a in v:
        a["sequencing"] = "spt"
    return v, list(WEIGHTS), True


STAGES = {"E1": stage_E1, "E2": stage_E2, "E3": stage_E3, "E4": stage_E4, "E5": stage_E5,
          "E6": stage_E6}


# ------------------------------------------------------------------ helpers
def instances(valid: bool):
    if not valid:
        return sorted(glob.glob(str(ROOT / "results" / "instances" / "dev" / "*.json")))
    # fixed validation subset: three replicates (k = 0, 1, 2) of every size of every set
    root = ROOT / "legacy_v1" / "results" / "instances" / "test"
    return sorted(p for p in glob.glob(str(root / "*.json"))
                  if p[-7:-5] in ("00", "01", "02"))


def best_known():
    """Best fitness per (weights, instance) over all runs of the design stages on the
    development instances."""
    parts = []
    for f in sorted(OUT.glob("E*/*/runs.csv")):
        if "_valid" in f.parent.parent.name:
            continue
        d = pd.read_csv(f, usecols=["instance", "fitness"])
        d["weights"] = f.parent.name
        parts.append(d)
    return pd.concat(parts).groupby(["weights", "instance"]).fitness.min()


def select(tag, algos, wnames):
    """Apply the selection rule to a finished stage; writes selected.json."""
    best = best_known()
    gaps = []
    for wn in wnames:
        df = pd.read_csv(OUT / tag / wn / "runs.csv")
        tab = an.instance_means(df, "fitness")
        b = best.loc[wn].reindex(tab.index)
        gaps.append((100 * (tab.div(b, axis=0) - 1)).mean().rename(wn))
    g = pd.concat(gaps, axis=1)
    g["mean"] = g.mean(axis=1)
    by_label = {a["label"]: a for a in algos}
    sel = {}
    for kind in dict.fromkeys(a["kind"] for a in algos):
        labs = [a["label"] for a in algos if a["kind"] == kind]
        lab = g.loc[labs, "mean"].idxmin()
        a = by_label[lab]
        sel[kind] = {"label": lab, "params": a["params"], "gap_pct": float(g.loc[lab, "mean"]),
                     "grid_size": len(labs),
                     "grid_min_median_max": [float(x) for x in
                                             np.quantile(g.loc[labs, "mean"], [0, 0.5, 1])]}
        if "sequencing" in a:
            sel[kind]["sequencing"] = a["sequencing"]
    (OUT / tag / "selected.json").write_text(json.dumps(sel, indent=1))
    g.round(4).to_csv(OUT / tag / "gaps_to_best_known.csv")
    print("selected (mean % gap to best-known over six weightings; grid min / median / max):")
    for k, v in sel.items():
        q = v["grid_min_median_max"]
        print(f"  {k:9s} {v['gap_pct']:7.3f}  [{q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}]  {v['label']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--valid", action="store_true")
    ap.add_argument("--select-only", action="store_true",
                    help="re-apply the selection rule to a stage that has already run")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--budget", type=int, default=1010)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    algos, wnames, tuning = STAGES[args.stage]()
    paths = instances(args.valid)
    tag = args.stage + ("_valid" if args.valid else "")
    out = OUT / tag
    if args.select_only:
        select(tag, algos, wnames)
        return
    rows = []
    t0 = time.time()
    for wn in wnames:
        jobs = rr.build_jobs(paths, algos, args.runs, args.seed, budget=args.budget,
                             weights=WEIGHTS[wn])
        df = rr.run_experiment(jobs, out / wn, workers=args.workers,
                               meta={"stage": tag, "weights": WEIGHTS[wn], "algos": algos,
                                     "runs": args.runs, "budget": args.budget,
                                     "base_seed": args.seed})
        for f in ("conv.npy", "assign.npy", "order.npy"):      # not needed for design stages
            (out / wn / f).unlink(missing_ok=True)
        tab = an.instance_means(df, "fitness")
        rk = an.average_ranks(tab, "fitness")
        best = tab.min(axis=1)
        for a in algos:
            lab = a["label"]
            row = {"weights": wn, "label": lab, "mean_F": tab[lab].mean(),
                   "avg_rank": rk[lab],
                   "gap_to_best_pct": float((100 * (tab[lab] / best - 1)).mean())}
            for met in ("ms_ratio", "rt_ratio", "cost_ratio", "fexp_ratio", "util"):
                row[met] = an.instance_means(df, met)[lab].mean()
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    print(f"[{tag}] {len(paths)} instances, {len(algos)} configurations, "
          f"{time.time() - t0:.0f} s -> {out}")
    if tuning and not args.valid:
        select(tag, algos, wnames)
        return
    piv = summ.pivot(index="label", columns="weights", values="gap_to_best_pct")[wnames]
    piv["mean"] = piv.mean(axis=1)
    print("mean % gap of the per-instance mean fitness to the best configuration of the stage")
    print(piv.loc[[a["label"] for a in algos]].round(3).to_string())
    pf = summ.pivot(index="label", columns="weights", values="mean_F")[wnames]
    print("mean fitness")
    print(pf.loc[[a["label"] for a in algos]].round(4).to_string())


if __name__ == "__main__":
    main()
