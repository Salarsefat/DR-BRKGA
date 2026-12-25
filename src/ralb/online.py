"""Rolling-horizon operation of the batch schedulers (version 2).

Tasks arrive over time.  Every ``period`` seconds the dispatcher collects the tasks that
arrived since the previous dispatch and calls a batch scheduler on them.  VM j can start
the new batch at its ready time r_j: the work committed by earlier dispatches that is
still unfinished at the dispatch instant.  The schedule returned for the batch is
committed without pre-emption or migration, and the next batch sees the new backlogs.
Every scheduler therefore solves a sequence of static batches with ready times, with the
evaluator, the bounds and the evaluation budget per call of the static experiments.

A stream is generated from a seed: the task lengths follow the distribution of test set
T1 (uniform) or T2 (log-normal), the failure rates and prices follow the same rules as
for the static instances, and the arrival instants are those of a Poisson process
conditioned on the number of tasks (independent uniform instants on the horizon).  The
horizon is chosen so that the offered work divided by the capacity of the cluster over
the horizon equals ``load``.
"""
from __future__ import annotations

import time

import numpy as np

from . import algorithms
from .instance import (Instance, failure_rates, prices, scaled_cluster, table2_cluster,
                       tasks_lognormal, tasks_uniform)
from .problem import DEFAULT_WEIGHTS, Problem
from .runner import job_seed


def make_stream(name: str, spec: dict) -> dict:
    """spec keys: cluster ('table2'|'scaled'), dist ('uniform'|'lognormal'), load,
    batch (expected tasks per dispatch), batches (dispatches per stream), seed."""
    rng = np.random.default_rng(int(spec["seed"]))
    if spec["cluster"] == "table2":
        s, host, _ = table2_cluster()
    else:
        s, host, _ = scaled_cluster(tuple(spec.get("counts", (4, 6, 12))))
    lam = failure_rates(s.size, rng)
    c = prices(s)
    nb = int(spec["batches"])
    n = int(spec["batch"]) * nb
    w = tasks_uniform(n, rng) if spec["dist"] == "uniform" else tasks_lognormal(n, rng)
    w = np.maximum(np.round(w), 1.0)
    horizon = float(w.sum() / (float(spec["load"]) * s.sum()))
    arr = np.sort(rng.uniform(0.0, horizon, n))
    return {"name": name, "w": w, "arr": arr, "s": s, "c": c, "lam": lam, "host": host,
            "period": horizon / nb, "batches": nb, "spec": dict(spec)}


def run_stream(stream: dict, algo: dict, base_seed: int, run: int, budget: int = 1010,
               weights=DEFAULT_WEIGHTS) -> dict:
    """Schedule one stream with one method; returns stream-level metrics.

    Response time of a task = completion instant - arrival instant (it includes the wait
    for the next dispatch, which is the same for every method).  Cost and failure
    exposure are charged for processing time, as in the static model."""
    s, c, lam = stream["s"], stream["c"], stream["lam"]
    w, arr = stream["w"], stream["arr"]
    period, nb = stream["period"], stream["batches"]
    avail = np.zeros(s.size)                 # instant at which each VM is free again
    comp = np.full(w.size, np.nan)
    vm = np.full(w.size, -1, dtype=np.int64)
    fits, sizes, used = [], [], 0
    t0 = time.perf_counter()
    for b in range(1, nb + 1):
        t = b * period
        idx = np.flatnonzero((arr > (b - 1) * period) & (arr <= t))
        if b == nb:                          # guard against rounding at the horizon
            idx = np.flatnonzero(arr > (b - 1) * period)
        if idx.size == 0:
            continue
        ready = np.maximum(avail - t, 0.0)
        inst = Instance(f"{stream['name']}_b{b:03d}", w[idx], s, c, lam, stream["host"],
                        ready=ready)
        algo_obj = algorithms.make(algo["kind"], algo.get("params"))
        seq = algo.get("sequencing") or getattr(algo_obj, "sequencing", "fcfs")
        prob = Problem(inst, weights, seq, budget)
        rng = np.random.default_rng(job_seed(base_seed, inst.name, algo["label"], run))
        algo_obj.run(prob, rng)
        f, _ = prob.best_metrics()
        fits.append(f)
        sizes.append(idx.size)
        used += prob.used
        ft = np.maximum(avail, t)
        for i in prob.best_order:            # commit in the submission order of the batch
            j = int(prob.best_a[i])
            ft[j] += inst.w[i] / s[j]
            comp[idx[i]] = ft[j]
            vm[idx[i]] = j
        avail = ft
    p = w / s[vm]
    resp = comp - arr
    cost, fexp = float((c[vm] * p).sum()), float((lam[vm] * p).sum())
    wsum = float(w.sum())
    return {"stream": stream["name"], "label": algo["label"], "kind": algo["kind"], "run": run,
            "dist": stream["spec"]["dist"], "load": stream["spec"]["load"],
            "n": int(w.size), "m": int(s.size), "batches": len(fits),
            "batch_mean": float(np.mean(sizes)),
            "resp_mean": float(resp.mean()), "resp_p95": float(np.quantile(resp, 0.95)),
            "resp_max": float(resp.max()), "finish": float(comp.max()),
            "cost_ratio": cost / (wsum * float(np.min(c / s))),
            "fexp_ratio": fexp / (wsum * float(np.min(lam / s))),
            "busy_share": float(p.sum() / (s.size * comp.max())),
            "F_batch": float(np.mean(fits)), "fe_used": int(used),
            "wall_s": time.perf_counter() - t0}
