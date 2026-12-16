"""Rebuild of the reliability-based GWO of Sefati, Mousavinasab & Zareh Farkhady
(J. Supercomput. 78:18-42, 2022; online 2021).

What the paper specifies and what we had to assume (see README, "Reference method"):

* GWO update, Eqs. 12-20, population 10 and 100 iterations (Table 3).
* Coefficient C: Eq. 15 defines C = 2 r2, while Table 3 lists C1 = C2 = 1.49445 (PSO
  constants).  Both are supported (``c_fixed=None`` or ``1.49445``); the dev phase picks.
* Threshold psi = AL + sigma on VM loads (Eqs. 21, 26, 27); overloaded VMs receive no
  tasks; reliability R = exp(-lambda t) (Eq. 24); load fitness LB = 1 - L (Eq. 22);
  roulette selection with probability proportional to X^alpha R^beta LB^gamma (Eq. 28).
  The repair runs in C (``ralb_ref_decode``); exponents default to 1 (not reported).
* Encoding is not defined in the paper beyond a "location vector"; we use one continuous
  dimension per task, floored to a VM index (cf. its Fig. 4).
* Fitness, Eq. 11: weighted sum of QoS values min-max normalised over the candidates
  (Eqs. 9-10).  ``fitness="faithful"`` re-normalises over the current wolves and leaders
  at every iteration (makespan, response time, cost minimised; utilisation maximised;
  equal weights).  ``fitness="common"`` uses the stationary bound-normalised fitness of
  all other methods.  The run's reported schedule is in both cases the best one under
  the common fitness (same protocol for every method).
"""
from __future__ import annotations

import numpy as np

from .classic import GWO
from .common import Leaders, gwo_step

_U64 = np.iinfo(np.uint64).max


class GWORef(GWO):
    name = "GWO-REF"
    stochastic = True

    def __init__(self, pop=10, c_fixed=None, alpha=1.0, beta=1.0, gamma=1.0, maxtt=0.0,
                 fitness="common", writeback=False, a_power=1.0):
        super().__init__(pop=pop, c_fixed=c_fixed, a_power=a_power)
        self.alpha, self.beta, self.gamma, self.maxtt = alpha, beta, gamma, maxtt
        self.fitness, self.writeback = fitness, writeback

    def decode(self, prob, X, rng):
        seed = int(rng.integers(0, 2**63 - 1))
        return prob.core.ref_decode(X, seed, self.alpha, self.beta, self.gamma, self.maxtt)

    @staticmethod
    def _faithful_scores(mets):
        # QoS of Sect. 3.4: makespan, response time, cost (min) and utilisation (max)
        q = np.column_stack([mets[:, 0], mets[:, 1], mets[:, 2], -mets[:, 4]])
        lo, hi = q.min(axis=0), q.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        z = np.where(hi > lo, (q - lo) / span, 0.0)
        return z.mean(axis=1)

    def run(self, prob, rng):
        if self.fitness == "common":
            return self._run_common(prob, rng)
        return self._run_faithful(prob, rng)

    def _run_common(self, prob, rng):
        m, pop = prob.m, self.pop
        ub = m - 1e-9
        X = rng.uniform(0.0, m, (pop, prob.n))
        A = self.decode(prob, X, rng)
        F = prob.evaluate(A)
        if self.writeback:
            X = A + 0.5
        L = Leaders(X.shape[1])
        L.update(X, F)
        L.fill_missing()
        T = max(1, (prob.budget - pop) // pop)
        t = 0
        while not prob.exhausted():
            a = max(0.0, 2.0 * (1.0 - min(t / T, 1.0) ** self.a_power))
            X = np.clip(gwo_step(X, L.pos, a, rng, self.c_fixed), 0.0, ub)
            A = self.decode(prob, X, rng)
            F = prob.evaluate(A)
            if self.writeback:
                X = np.clip(A + 0.5, 0.0, ub)
            L.update(X, F)
            t += 1

    def _run_faithful(self, prob, rng):
        m, pop, n = prob.m, self.pop, prob.n
        ub = m - 1e-9
        X = rng.uniform(0.0, m, (pop, n))
        A = self.decode(prob, X, rng)
        F, M = prob.evaluate(A, with_metrics=True)
        ok = np.isfinite(F)
        Lpos, Lmet = X[ok].copy(), M[ok].copy()
        sc = self._faithful_scores(Lmet)
        top = np.argsort(sc, kind="stable")[:3]
        Lpos, Lmet = Lpos[top], Lmet[top]
        while Lpos.shape[0] < 3:
            Lpos = np.vstack([Lpos, Lpos[:1]])
            Lmet = np.vstack([Lmet, Lmet[:1]])
        T = max(1, (prob.budget - pop) // pop)
        t = 0
        while not prob.exhausted():
            a = max(0.0, 2.0 - 2.0 * t / T)
            X = np.clip(gwo_step(X, Lpos, a, rng, self.c_fixed), 0.0, ub)
            A = self.decode(prob, X, rng)
            F, M = prob.evaluate(A, with_metrics=True)
            ok = np.isfinite(F)
            if self.writeback:
                X = np.clip(A + 0.5, 0.0, ub)
            P = np.vstack([X[ok], Lpos])
            Mm = np.vstack([M[ok], Lmet])
            sc = self._faithful_scores(Mm)     # non-stationary normalisation (Eqs. 9-10)
            top = np.argsort(sc, kind="stable")[:3]
            Lpos, Lmet = P[top].copy(), Mm[top].copy()
            t += 1
