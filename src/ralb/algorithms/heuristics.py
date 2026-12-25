"""Deterministic list-scheduling heuristics used as context baselines.

Each heuristic returns an assignment and the submission order it implies. When a run
uses SPT sequencing (sequencing-controlled comparison), the order is replaced by the
instance's SPT order before evaluation.
"""
from __future__ import annotations

import numpy as np


class Heuristic:
    name = "H"
    stochastic = False

    def __init__(self, **params):
        self.params = params

    def schedule(self, inst):  # pragma: no cover - abstract
        raise NotImplementedError

    def run(self, prob, rng):
        a, order = self.schedule(prob.inst)
        if prob.sequencing == "spt":
            order = prob.inst.spt
        prob.evaluate_with_order(np.asarray(a, dtype=np.int32), np.asarray(order, dtype=np.int32))


class RoundRobin(Heuristic):
    """CloudSim's default broker behaviour: cloudlet i is bound to VM i mod m."""
    name = "RR"

    def schedule(self, inst):
        return np.arange(inst.n) % inst.m, inst.fcfs


class MCT(Heuristic):
    """Minimum completion time: tasks in submission order, each to the VM that
    finishes it earliest."""
    name = "MCT"

    def schedule(self, inst):
        ft = _start_times(inst)
        a = np.empty(inst.n, dtype=np.int32)
        for i in range(inst.n):
            ct = ft + inst.w[i] / inst.s
            j = int(np.argmin(ct))
            a[i] = j
            ft[j] = ct[j]
        return a, inst.fcfs


def _start_times(inst):
    """Time at which each VM can start the batch: zero in the static setting, the VM's
    ready time when the batch arrives behind committed work (version 2)."""
    ready = getattr(inst, "ready", None)
    return np.zeros(inst.m) if ready is None else np.array(ready, dtype=np.float64)


def _min_max_min(inst, maxmin: bool):
    n, m = inst.n, inst.m
    T = inst.w[:, None] / inst.s[None, :]
    ft = _start_times(inst)
    left = np.ones(n, dtype=bool)
    a = np.empty(n, dtype=np.int32)
    order = np.empty(n, dtype=np.int32)
    rows = np.arange(n)
    for k in range(n):
        ct = ft[None, :] + T
        bj = np.argmin(ct, axis=1)
        bc = ct[rows, bj]
        if maxmin:
            i = int(np.argmax(np.where(left, bc, -np.inf)))
        else:
            i = int(np.argmin(np.where(left, bc, np.inf)))
        j = int(bj[i])
        a[i] = j
        ft[j] += T[i, j]
        left[i] = False
        order[k] = i
    return a, order


class MinMin(Heuristic):
    """Min-Min (Ibarra & Kim 1977; Braun et al. 2001); order = mapping order."""
    name = "MinMin"

    def schedule(self, inst):
        return _min_max_min(inst, maxmin=False)


class MaxMin(Heuristic):
    """Max-Min (Braun et al. 2001); order = mapping order."""
    name = "MaxMin"

    def schedule(self, inst):
        return _min_max_min(inst, maxmin=True)
