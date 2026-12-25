#!/usr/bin/env python3
"""Re-run a recorded development stage or test experiment from its stored records and,
with --check, compare every re-run with the stored result.

Each stage folder holds runs.csv (one row per run, with its seed) and meta.json (the
algorithm settings, budget and weights).  This script rebuilds every job from those two
files, so it reproduces a stage without knowing how it was launched (the development
stages D0-D4 were run from notebook cells with scripts/dev_helpers.py).  Stage D5 is
reproduced with scripts/tune_dev.py instead, because its configurations come from
configs/tuning_grids.yaml.

    python scripts/rerun_stage.py results/test/main_T2 --sample 50 --check
    python scripts/rerun_stage.py results/dev/D2_defaults_v2 --check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb import runner  # noqa: E402
from ralb.problem import DEFAULT_WEIGHTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", help="folder with runs.csv and meta.json")
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--sample", type=int, default=0, help="re-run a random sample of rows (0 = all)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the row sample")
    ap.add_argument("--check", action="store_true", help="compare with the stored results")
    args = ap.parse_args()
    stage = Path(args.stage)
    meta = json.loads((stage / "meta.json").read_text())
    algos = meta.get("algos") or meta.get("algorithms")
    if algos is None:
        sys.exit("this stage records no algorithm list (D5): use scripts/tune_dev.py")
    by_label = {a["label"]: a for a in algos}
    df = pd.read_csv(stage / "runs.csv", float_precision="round_trip")
    if args.sample:
        df = df.sample(n=min(args.sample, len(df)), random_state=args.seed)
    phase = "dev" if stage.parent.name.startswith("dev") else "test"
    budget = int(meta.get("budget", 1010))
    weights = meta.get("weights", list(DEFAULT_WEIGHTS))
    # stages D0 and D1 predate the fitness_version column; they used the linear v1 fitness
    default_fitness = meta.get("fitness", "v1")
    n_diff, worst = 0, 0.0
    for r in df.itertuples():
        a = by_label[r.label]
        job = {"instance": str(Path(args.instances) / phase / f"{r.instance}.json"),
               "label": r.label, "kind": r.kind, "params": a.get("params", {}), "run": int(r.run),
               "seed": int(r.seed), "budget": budget, "weights": weights,
               "sequencing": r.sequencing, "conv_every": 10,
               "fitness": getattr(r, "fitness_version", default_fitness)}
        out = runner.run_one(job)["row"]
        d = abs(out["fitness"] - r.fitness)
        worst = max(worst, d)
        n_diff += int(d != 0.0)
    print(f"{stage.name}: re-ran {len(df)} runs")
    if args.check:
        print(f"identical fitness: {len(df) - n_diff} of {len(df)}; largest difference {worst:.3g}")
        sys.exit(1 if n_diff else 0)


if __name__ == "__main__":
    main()
