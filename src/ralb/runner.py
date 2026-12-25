"""Experiment runner: (instance x algorithm x run) jobs, executed in parallel, with
deterministic per-job seeds and row-aligned outputs.

Outputs of :func:`run_experiment` (in ``out_dir``):
  runs.csv     one row per job (metrics of the best schedule found, budget used, time)
  conv.npy     best-so-far fitness every ``conv_every`` evaluations (row-aligned)
  assign.npy   best assignment per job (int16, padded with -1; row-aligned)
  order.npy    submission order of that assignment (int16, padded; row-aligned)
  meta.json    the configuration that produced the files
"""
from __future__ import annotations

import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import algorithms
from .core import MET_NAMES
from .instance import Instance
from .problem import DEFAULT_WEIGHTS, Problem

_INST_CACHE: dict[str, Instance] = {}


def job_seed(base_seed: int, inst_name: str, label: str, run: int) -> int:
    ss = np.random.SeedSequence([int(base_seed), zlib.crc32(inst_name.encode()),
                                 zlib.crc32(label.encode()), int(run)])
    return int(ss.generate_state(1, np.uint64)[0] & np.uint64(2**63 - 1))


def _load(path: str) -> Instance:
    inst = _INST_CACHE.get(path)
    if inst is None:
        inst = Instance.load(Path(path))
        _INST_CACHE[path] = inst
    return inst


def conv_array(prob: Problem) -> np.ndarray:
    K = prob.budget // prob.conv_every
    rec = prob.convergence()
    out = np.empty(K)
    ptr, last = 0, (rec[0, 1] if rec.size else prob.best_f)
    for k in range(K):
        e = (k + 1) * prob.conv_every
        while ptr < rec.shape[0] and rec[ptr, 0] <= e:
            last = rec[ptr, 1]
            ptr += 1
        out[k] = last
    if prob.used < prob.budget:            # finished early (heuristics): forward fill
        k0 = prob.used // prob.conv_every
        out[k0:] = prob.best_f
    return out


def run_one(job: dict) -> dict:
    inst = _load(job["instance"])
    algo = algorithms.make(job["kind"], job.get("params"))
    seq = job.get("sequencing") or getattr(algo, "sequencing", "fcfs")
    prob = Problem(inst, job.get("weights", DEFAULT_WEIGHTS), seq, job.get("budget", 1010),
                   job.get("conv_every", 10), fitness=job.get("fitness", "v2"))
    rng = np.random.default_rng(job["seed"])
    t0 = time.perf_counter()
    algo.run(prob, rng)
    wall = time.perf_counter() - t0
    f, met = prob.best_metrics()
    row = {"instance": inst.name, "label": job["label"], "kind": job["kind"], "run": job["run"],
           "seed": job["seed"], "n": inst.n, "m": inst.m, "sequencing": seq,
           "fitness_version": prob.fitness,
           "fitness": f, "fe_used": prob.used, "wall_s": wall}
    for k, v in zip(MET_NAMES, met):
        row[k] = float(v)
    b = inst.bounds
    row.update({"ms_ratio": met[0] / b[0], "rt_ratio": met[1] / b[1],
                "cost_ratio": met[2] / b[2], "fexp_ratio": met[3] / b[3]})
    for k in ("scenario", "dist", "cluster"):
        if k in inst.meta:
            row[k] = inst.meta[k]
    return {"row": row, "conv": conv_array(prob), "assign": prob.best_a,
            "order": prob.best_order}


def build_jobs(instance_paths, algos, runs, base_seed, budget=1010, weights=DEFAULT_WEIGHTS,
               sequencing=None, conv_every=10, fitness="v2"):
    """algos: list of dicts {label, kind, params}. Deterministic heuristics get 1 run."""
    jobs = []
    for p in instance_paths:
        name = Path(p).stem
        for a in algos:
            stoch = getattr(algorithms.REGISTRY[a["kind"]], "stochastic", True)
            nr = runs if stoch else 1
            for r in range(nr):
                jobs.append({"instance": str(p), "label": a["label"], "kind": a["kind"],
                             "params": a.get("params", {}), "run": r,
                             "seed": job_seed(base_seed, name, a["label"], r),
                             "budget": budget, "weights": list(weights),
                             "sequencing": a.get("sequencing", sequencing),
                             "conv_every": conv_every, "fitness": fitness})
    return jobs


def _pad(rows, n_max, fill=-1):
    out = np.full((len(rows), n_max), fill, dtype=np.int16)
    for k, r in enumerate(rows):
        if r is not None:
            out[k, :len(r)] = r
    return out


def run_experiment(jobs, out_dir, workers=None, meta=None, chunksize=4, progress=None,
                   keep=("conv", "assign", "order")):
    """``keep`` names the row-aligned arrays to store next to runs.csv (version 2: large
    experiments keep only what later steps read)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or min(2, os.cpu_count() or 1)
    from .core import build
    build()                                  # compile once before forking
    t0 = time.perf_counter()
    if workers == 1:
        res = [run_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(run_one, jobs, chunksize=chunksize))
    rows = [r["row"] for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "runs.csv", index=False)
    if "conv" in keep:
        np.save(out_dir / "conv.npy", np.vstack([r["conv"] for r in res]))
    n_max = max(len(r["assign"]) for r in res)
    if "assign" in keep:
        np.save(out_dir / "assign.npy", _pad([r["assign"] for r in res], n_max))
    if "order" in keep:
        np.save(out_dir / "order.npy", _pad([r["order"] for r in res], n_max))
    info = {"n_jobs": len(jobs), "workers": workers, "elapsed_s": time.perf_counter() - t0}
    if meta:
        info.update(meta)
    (out_dir / "meta.json").write_text(json.dumps(info, indent=2, default=str))
    return df
