#!/usr/bin/env python3
"""Run one test-phase experiment defined in configs/experiments_test.yaml.

    python scripts/run_test.py main_T1 --instances results/instances --out results/test
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ralb.runner as rr  # noqa: E402
from ralb import algorithms  # noqa: E402


def select_instances(inst_root: Path, sets, ns=None):
    paths = []
    for p in sorted((inst_root / "test").glob("*.json")):
        m = re.match(r"(T\d)_\w+?_n(\d+)_k\d+", p.stem)
        if not m or m.group(1) not in sets:
            continue
        if ns is not None and int(m.group(2)) not in ns:
            continue
        paths.append(str(p))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiments_test.yaml"))
    ap.add_argument("--algorithms", default=str(ROOT / "configs" / "algorithms_final.yaml"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--out", default=str(ROOT / "results" / "test"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    algcfg = yaml.safe_load(Path(args.algorithms).read_text())
    ex = cfg["experiments"][args.experiment]
    algos = algcfg[ex["algorithms"] if ex["algorithms"] != "main" else "algorithms"]
    if ex.get("stochastic_only"):
        algos = [a for a in algos
                 if getattr(algorithms.REGISTRY[a["kind"]], "stochastic", True)]
    paths = select_instances(Path(args.instances), ex["sets"], ex.get("ns"))
    jobs = rr.build_jobs(paths, algos, cfg["runs"], cfg["base_seed"],
                         budget=ex.get("budget", cfg["budget"]),
                         weights=ex.get("weights", cfg["weights"]),
                         sequencing=ex.get("sequencing"), fitness=cfg["fitness"])
    print(f"{args.experiment}: {len(paths)} instances, {len(algos)} methods, "
          f"{len(jobs)} jobs", flush=True)
    out = Path(args.out) / args.experiment
    df = rr.run_experiment(jobs, out, workers=args.workers,
                           meta={"experiment": args.experiment, **ex,
                                 "algorithms": algos, "runs": cfg["runs"],
                                 "base_seed": cfg["base_seed"]})
    print(f"done: {len(df)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
