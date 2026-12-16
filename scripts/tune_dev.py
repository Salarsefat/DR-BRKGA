#!/usr/bin/env python3
"""Stage D5: equal-effort tuning grids on the development instances.

    python scripts/tune_dev.py --methods GA PSO ABC GWO GWO-REF RKGA RKPSO ILS \
        --instances results/instances --out results/dev/D5_tuning
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ralb.runner as rr  # noqa: E402


def expand(method: str, grid: dict) -> list[dict]:
    keys = list(grid)
    out = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        params = {}
        for k, v in p.items():
            if k == "c1c2":
                params["c1"] = params["c2"] = v
            elif k == "exponents":
                params["alpha"], params["beta"], params["gamma"] = v
            else:
                params[k] = v
        label = method + "|" + ",".join(f"{k}={p[k]}" for k in keys)
        out.append({"label": label, "kind": method, "params": params})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--grids", default=str(ROOT / "configs" / "tuning_grids.yaml"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--out", default=str(ROOT / "results" / "dev" / "D5_tuning"))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=555)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    grids = yaml.safe_load(Path(args.grids).read_text())
    algos = []
    for m in args.methods:
        algos += expand(m, grids[m])
    dev = sorted(Path(args.instances, "dev").glob("*.json"))
    jobs = rr.build_jobs([str(p) for p in dev], algos, args.runs, args.seed)
    print(f"{len(algos)} configurations, {len(jobs)} jobs", flush=True)
    df = rr.run_experiment(jobs, args.out, workers=args.workers,
                           meta={"stage": "D5_tuning", "methods": args.methods,
                                 "n_configs": len(algos), "runs": args.runs})
    print(f"done: {len(df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
