#!/usr/bin/env python3
"""Certified lower bounds on the fitness of every schedule of the test instances.

    python scripts/certify_v2.py                      # -> results/stats/certificates.csv
    python scripts/certify_v2.py --sets T1 --workers 1

For every instance of the main experiments (equal weights) the script computes

* ``root_lb``: the relaxation with divisible work (src/ralb/bounds.py, FitnessBound), and
* ``lb``: the joint certificate (certify_joint), which adds the position-indexed linear
  programme for the response time, on the seven-VM sets T1-T3; on the 40-VM and 100-VM
  sets the linear programme is too large and ``lb`` = ``root_lb``.

``incumbent`` is the best fitness that any method reached in any run of the main
experiment; it only prunes the search of the joint certificate, so the bound is valid
whatever its value.  The number of linear programmes per instance is fixed in advance by
the batch size (LPS below); it limits the computing time, not the validity of the bound.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb.bounds import certify_joint, fitness_lower_bound  # noqa: E402
from ralb.instance import Instance  # noqa: E402

# linear programmes per instance, by batch size (seven-VM sets)
LPS = {20: 300, 30: 200, 40: 150, 50: 120, 60: 100, 70: 80, 80: 80}


def _job(a):
    path, incumbent, weights, max_lps = a
    inst = Instance.load(Path(path))
    t0 = time.perf_counter()
    if max_lps > 0:
        r = certify_joint(inst, weights, incumbent, max_lps=max_lps)
        root, lb, lps = r["root_lb"], r["lb"], r["lps"]
    else:
        r = fitness_lower_bound(inst, weights)
        root = lb = min(r["lb"], incumbent)
        lps = 0
    return {"instance": inst.name, "n": inst.n, "m": inst.m, "incumbent": incumbent,
            "root_lb": root, "lb": lb, "lps": lps, "affine_prices": r["affine_prices"],
            "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "test"))
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances" / "test"))
    ap.add_argument("--out", default=str(ROOT / "results" / "stats"))
    ap.add_argument("--sets", nargs="+", default=["T1", "T2", "T3", "T4", "T5"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "experiments_v2.yaml").read_text())
    jobs = []
    for s in args.sets:
        df = pd.read_csv(Path(args.runs) / f"main_{s}" / "runs.csv")
        best = df.groupby("instance").fitness.min()
        for name, f in best.items():
            n = int(re.search(r"_n(\d+)_", name).group(1))
            jobs.append((str(Path(args.instances) / f"{name}.json"), float(f), cfg["weights"],
                         LPS.get(n, 0) if s in ("T1", "T2", "T3") else 0))
    jobs.sort(key=lambda j: -j[3])                   # long jobs first
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=1))
    res = pd.DataFrame(rows).sort_values("instance")
    res.insert(1, "set", res.instance.str[:2])
    res["gap_root"] = res.incumbent - res.root_lb
    res["gap"] = res.incumbent - res.lb
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "certificates.csv" if len(args.sets) == 5 else f"certificates_{'_'.join(args.sets)}.csv"
    res.to_csv(out / name, index=False)
    print(f"{len(res)} instances, {time.time() - t0:.0f} s -> {out / name}")
    print(res.groupby(["set", "n"])[["gap_root", "gap", "lps", "seconds"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
