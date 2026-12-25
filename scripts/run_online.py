#!/usr/bin/env python3
"""Rolling-horizon experiment of configs/experiments_v2.yaml (block `online`).

    python scripts/run_online.py                 # -> results/test/online/runs.csv

Every method of the frozen `main` group schedules every stream (src/ralb/online.py);
stochastic methods are run `runs` times per stream, deterministic ones once.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb import algorithms  # noqa: E402
from ralb.online import make_stream, run_stream  # noqa: E402

_STREAMS: dict[str, dict] = {}


def stream_specs(oc):
    specs, k = [], 0
    for dist in oc["dists"]:
        for load in oc["loads"]:
            for r in range(int(oc["streams"])):
                name = f"S_{'u' if dist == 'uniform' else 'ln'}_l{int(round(100 * load)):03d}_k{r:02d}"
                specs.append((name, {"cluster": oc["cluster"], "dist": dist, "load": load,
                                     "batch": oc["batch"], "batches": oc["batches"],
                                     "seed": int(oc["seed0"]) + k}))
                k += 1
    return specs


def _one(job):
    name, spec, algo, base_seed, run, budget, weights = job
    st = _STREAMS.get(name)
    if st is None:
        st = _STREAMS[name] = make_stream(name, spec)
    return run_stream(st, algo, base_seed, run, budget, weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiments_v2.yaml"))
    ap.add_argument("--algorithms", default=str(ROOT / "configs" / "algorithms_v2.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "test" / "online"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    oc = cfg["online"]
    algos = yaml.safe_load(Path(args.algorithms).read_text())[oc["algorithms"]]
    jobs = []
    for name, spec in stream_specs(oc):
        for a in algos:
            stoch = getattr(algorithms.REGISTRY[a["kind"]], "stochastic", True)
            for r in range(int(oc["runs"]) if stoch else 1):
                jobs.append((name, spec, a, cfg["base_seed"], r, cfg["budget"], cfg["weights"]))
    print(f"online: {len(stream_specs(oc))} streams, {len(algos)} methods, {len(jobs)} jobs",
          flush=True)
    from ralb.core import build
    build()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=2))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    (out / "meta.json").write_text(json.dumps(
        {"experiment": "online", **oc, "n_jobs": len(jobs), "elapsed_s": time.time() - t0,
         "base_seed": cfg["base_seed"], "budget": cfg["budget"], "weights": cfg["weights"]},
        indent=2))
    print(f"done: {len(df)} rows -> {out}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
