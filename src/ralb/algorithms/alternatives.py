"""Searchers that share the decoder framework (random keys, QoS-aware decoder, SPT
sequencing, seeding, budgeted local search) of :mod:`ralb.algorithms.proposed`:

* RKGA  - biased random-key genetic algorithm (Bean 1994; Goncalves & Resende 2011);
          selected on the development data as the final method, reported as DR-BRKGA
* RKPSO - PSO over the same random keys (reported as DR-PSO)
* ILS   - iterated local search started from the decoder's LPT seed (dev only)
"""
from __future__ import annotations

import numpy as np

from .proposed import DRGWO


class RKGA(DRGWO):
    name = "RKGA"

    def __init__(self, n_elite=2, n_mut=2, rho=0.7, **kw):
        super().__init__(**kw)
        self.n_elite, self.n_mut, self.rho = int(n_elite), int(n_mut), rho

    def _run_rk(self, prob, rng, ls_budget):
        n, pop = prob.n, self.pop
        dim = 2 * n + 1
        X = rng.random((pop, dim))
        if self.seeding:
            self._seed_keys(prob, X)
        F = prob.evaluate(self._decode(prob, X))
        ne, nm = self.n_elite, self.n_mut
        while prob.remaining() > ls_budget:
            o = np.argsort(F, kind="stable")
            E, NE = X[o[:ne]], X[o[ne:]]
            kids = pop - ne - nm
            Mut = rng.random((nm, dim))
            pa = E[rng.integers(0, ne, kids)]
            pb = NE[rng.integers(0, NE.shape[0], kids)]
            Kids = np.where(rng.random((kids, dim)) < self.rho, pa, pb)
            new = np.vstack([Mut, Kids])
            k = min(new.shape[0], prob.remaining() - ls_budget)
            Fn = prob.evaluate(self._decode(prob, new[:k]))[:k]
            X = np.vstack([E, new[:k]])
            F = np.concatenate([F[o[:ne]], Fn])

    def _run_direct(self, prob, rng, ls_budget):
        """Ablation: the same BRKGA operators on integer VM-index vectors (no decoder),
        keeping the decoder-built seeds, SPT sequencing and the local search."""
        n, m, pop = prob.n, prob.m, self.pop
        P = rng.integers(0, m, size=(pop, n)).astype(np.int32)
        if self.seeding:
            keys = rng.random((self.n_seeds, 2 * n + 1))
            self._seed_keys(prob, keys)
            P[:self.n_seeds] = self._decode(prob, keys)
        F = prob.evaluate(P)
        ne, nm = self.n_elite, self.n_mut
        while prob.remaining() > ls_budget:
            o = np.argsort(F, kind="stable")
            E, NE = P[o[:ne]], P[o[ne:]]
            kids = pop - ne - nm
            Mut = rng.integers(0, m, size=(nm, n))
            pa = E[rng.integers(0, ne, kids)]
            pb = NE[rng.integers(0, NE.shape[0], kids)]
            Kids = np.where(rng.random((kids, n)) < self.rho, pa, pb)
            new = np.vstack([Mut, Kids]).astype(np.int32)
            k = min(new.shape[0], prob.remaining() - ls_budget)
            Fn = prob.evaluate(new[:k])[:k]
            P = np.vstack([E, new[:k]])
            F = np.concatenate([F[o[:ne]], Fn])


class RKPSO(DRGWO):
    name = "RKPSO"

    def __init__(self, w=0.729, c1=1.49445, c2=1.49445, vmax=0.2, **kw):
        super().__init__(**kw)
        self.w, self.c1, self.c2, self.vmax = w, c1, c2, vmax

    def _run_rk(self, prob, rng, ls_budget):
        n, pop = prob.n, self.pop
        dim = 2 * n + 1
        X = rng.random((pop, dim))
        if self.seeding:
            self._seed_keys(prob, X)
        V = np.zeros((pop, dim))
        F = prob.evaluate(self._decode(prob, X))
        pb, pf = X.copy(), F.copy()
        while prob.remaining() > ls_budget:
            k = min(pop, prob.remaining() - ls_budget)
            g = int(np.argmin(pf))
            r1, r2 = rng.random((pop, dim)), rng.random((pop, dim))
            V = self.w * V + self.c1 * r1 * (pb - X) + self.c2 * r2 * (pb[g] - X)
            np.clip(V, -self.vmax, self.vmax, out=V)
            X = np.clip(X + V, 0.0, 1.0)
            F = np.full(pop, np.inf)
            F[:k] = prob.evaluate(self._decode(prob, X[:k]))[:k]
            imp = F < pf
            pb[imp], pf[imp] = X[imp], F[imp]


class ILS(DRGWO):
    """Iterated local search: LPT-seeded decoder solution, then alternating budgeted
    local-search chunks and random kicks from the incumbent."""
    name = "ILS"

    def __init__(self, ls_chunk=100, kick=3, **kw):
        kw.setdefault("ls_frac", 0.0)
        super().__init__(**kw)
        self.ls_chunk, self.kick = int(ls_chunk), int(kick)

    def run(self, prob, rng):
        n, m = prob.n, prob.m
        keys = rng.random((1, 2 * n + 1))
        self._seed_keys(prob, keys)
        a = self._decode(prob, keys)[0]
        f = prob.evaluate(a[None, :])[0]
        cur_a, cur_f = a, f
        while not prob.exhausted():
            cur_a, cur_f = prob.local_search(cur_a, cur_f, self.ls_chunk,
                                             seed=int(rng.integers(0, 2**63 - 1)),
                                             p_bott=self.p_bott, p_swap=self.p_swap,
                                             p_guide=self.p_guide)
            if prob.exhausted():
                break
            b = prob.best_a.copy()
            for _ in range(self.kick):
                b[rng.integers(n)] = rng.integers(m)
            fb = prob.evaluate(b[None, :])[0]
            cur_a, cur_f = b, fb
