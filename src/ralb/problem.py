"""Budgeted optimisation problem wrapper shared by all algorithms.

Every candidate schedule that an algorithm evaluates goes through
:meth:`Problem.evaluate` (or :meth:`Problem.local_search`), which counts fitness
evaluations against a hard budget, keeps the best schedule seen so far and records a
convergence trace (best-so-far fitness after every ``conv_every`` evaluations).  The
schedule reported for a run is always the best evaluated one, so all methods are
compared under the same protocol.
"""
from __future__ import annotations

import numpy as np

from .core import CoreInstance
from .instance import Instance

DEFAULT_WEIGHTS = (0.2, 0.2, 0.2, 0.2, 0.2)  # makespan, response time, cost, failure exp., 1/U


def reference_schedule(inst: Instance, core: CoreInstance) -> np.ndarray:
    """LPT/ECT list schedule (longest task first, earliest completion time): the
    deterministic balanced schedule whose metrics linearise fitness v2 in the decoder."""
    n = inst.n
    x = np.zeros((1, 2 * n + 1))
    x[0, :n] = inst.w / inst.w.max()
    return core.decode(x, 0.0, 1.0, 1.0, False, 0)[0]


def reference_scale(inst: Instance, core: CoreInstance) -> np.ndarray:
    """Makespan, mean response time, cost, failure exposure and total busy time of the
    LPT/ECT reference schedule (the last one is read by decoder mode 3 only)."""
    a = reference_schedule(inst, core)
    _, met = core.eval_one(a, inst.spt)
    return np.array([met[0], met[1], met[2], met[3], met[6]])


class Problem:
    def __init__(self, inst: Instance, weights=DEFAULT_WEIGHTS, sequencing: str = "fcfs",
                 budget: int = 1010, conv_every: int = 10, fitness: str = "v2"):
        if sequencing not in ("fcfs", "spt"):
            raise ValueError(sequencing)
        self.inst = inst
        self.n, self.m = inst.n, inst.m
        self.sequencing = sequencing
        self.order = inst.spt if sequencing == "spt" else inst.fcfs
        self.weights = np.asarray(weights, dtype=np.float64)
        self.fitness = fitness
        self.core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, self.weights,
                                 fitness=fitness, ready=inst.ready)
        if fitness == "v2":
            self.core.set_scale(reference_scale(inst, self.core))
        self.budget = int(budget)
        self.used = 0
        self.best_f = np.inf
        self.best_a = None
        self.best_order = None
        self.conv_every = int(conv_every)
        self._conv = []          # list of (evaluations, best-so-far)

    # ---------------------------------------------------------------- utils
    def remaining(self) -> int:
        return self.budget - self.used

    def exhausted(self) -> bool:
        return self.used >= self.budget

    def _record(self, best_after: np.ndarray):
        """best_after[k] = best-so-far after evaluation number used0 + k + 1."""
        used0 = self.used - best_after.size
        e = np.arange(used0 + 1, self.used + 1)
        mask = (e % self.conv_every == 0)
        for ee, bb in zip(e[mask], best_after[mask]):
            self._conv.append((int(ee), float(bb)))

    def _update_best(self, fit: np.ndarray, assigns: np.ndarray, order=None):
        k = int(np.argmin(fit))
        if fit[k] < self.best_f:
            self.best_f = float(fit[k])
            self.best_a = np.array(assigns[k], dtype=np.int32)
            self.best_order = np.array(self.order if order is None else order, dtype=np.int32)

    # ------------------------------------------------------------- evaluate
    def evaluate(self, assigns: np.ndarray, with_metrics: bool = False):
        """Evaluate a batch (P x n) of assignments under the problem's sequencing.
        If fewer evaluations remain than rows, only the first rows are evaluated and
        the remaining entries of the returned fitness are +inf."""
        A = np.atleast_2d(np.asarray(assigns, dtype=np.int32))
        P = A.shape[0]
        k = min(P, self.remaining())
        fit = np.full(P, np.inf)
        mets = np.full((P, 8), np.nan) if with_metrics else None
        if k <= 0:
            return (fit, mets) if with_metrics else fit
        if with_metrics:
            f, mt = self.core.eval_pop(A[:k], self.order, with_metrics=True)
            mets[:k] = mt
        else:
            f = self.core.eval_pop(A[:k], self.order)
        fit[:k] = f
        prev = self.best_f
        self.used += k
        self._update_best(f, A[:k])
        self._record(np.minimum.accumulate(np.minimum(f, prev)))
        return (fit, mets) if with_metrics else fit

    def evaluate_with_order(self, assign: np.ndarray, order: np.ndarray) -> float:
        """Single evaluation with a custom submission order (heuristics)."""
        if self.remaining() <= 0:
            return np.inf
        f, _ = self.core.eval_one(assign, order)
        prev = self.best_f
        self.used += 1
        self._update_best(np.array([f]), np.atleast_2d(assign), order=order)
        self._record(np.array([min(f, prev)]))
        return f

    def local_search(self, assign, fit, budget, seed, p_bott=0.5, p_swap=0.3, p_guide=0.0):
        """Budgeted bottleneck local search (C core) on `assign` under the problem's
        sequencing; every candidate counts as one evaluation."""
        budget = min(int(budget), self.remaining())
        if budget <= 0:
            return np.asarray(assign, dtype=np.int32), fit
        a, f, used, trace = self.core.local_search(assign, self.order, fit, budget, seed,
                                                   p_bott, p_swap, p_guide)
        prev = self.best_f
        self.used += used
        if f < self.best_f:
            self.best_f = f
            self.best_a = a.copy()
            self.best_order = np.array(self.order, dtype=np.int32)
        if used:
            self._record(np.minimum.accumulate(np.minimum(trace, prev)))
        return a, f

    # -------------------------------------------------------------- results
    def convergence(self) -> np.ndarray:
        return np.array(self._conv, dtype=np.float64).reshape(-1, 2)

    def best_metrics(self):
        f, met = self.core.eval_one(self.best_a, self.best_order)
        return f, met
