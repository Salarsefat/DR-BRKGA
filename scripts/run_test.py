#!/usr/bin/env python3
"""Run one version-2 test-phase experiment of configs/experiments_v2.yaml.

    python scripts/run_test.py main_T1
    python scripts/run_test.py all          # every experiment, in the order of the file
"""
from __future__ import annotations

import argparse
import re
import sys
import time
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


def run(name, cfg, algcfg, args):
    ex = cfg["experiments"][name]
    algos = algcfg[ex["algorithms"]]
    if ex.get("stochastic_only"):
        algos = [a for a in algos
                 if getattr(algorithms.REGISTRY[a["kind"]], "stochastic", True)]
    paths = select_instances(Path(args.instances), ex["sets"], ex.get("ns"))
    runs = ex.get("runs", cfg["runs"])
    jobs = rr.build_jobs(paths, algos, runs, cfg["base_seed"],
                         budget=ex.get("budget", cfg["budget"]),
                         weights=ex.get("weights", cfg["weights"]),
                         sequencing=ex.get("sequencing"), fitness=cfg["fitness"])
    print(f"{name}: {len(paths)} instances, {len(algos)} methods, {len(jobs)} jobs", flush=True)
    out = Path(args.out) / name
    t0 = time.time()
    df = rr.run_experiment(jobs, out, workers=args.workers, keep=tuple(ex.get("keep", [])),
                           meta={"experiment": name, **ex, "algorithms": algos, "runs": runs,
                                 "budget": ex.get("budget", cfg["budget"]),
                                 "weights": ex.get("weights", cfg["weights"]),
                                 "base_seed": cfg["base_seed"]})
    print(f"done: {len(df)} rows -> {out}  ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", nargs="+")
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiments_v2.yaml"))
    ap.add_argument("--algorithms", default=str(ROOT / "configs" / "algorithms_v2.yaml"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--out", default=str(ROOT / "results" / "test"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    algcfg = yaml.safe_load(Path(args.algorithms).read_text())
    names = list(cfg["experiments"]) if args.experiment == ["all"] else args.experiment
    for name in names:
        run(name, cfg, algcfg, args)


if __name__ == "__main__":
    main()
