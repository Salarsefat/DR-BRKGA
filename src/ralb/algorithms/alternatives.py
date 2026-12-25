"""Searchers that share the decoder framework (random keys, QoS-aware decoder, SPT
sequencing, seeding, budgeted local search) of :mod:`ralb.algorithms.proposed`:

* RKGA  - biased random-key genetic algorithm (Bean 1994; Goncalves & Resende 2011);
          selected on the development data as the final method, reported as DR-BRKGA
* RKPSO - PSO over the same random keys (reported as DR-PSO)
* ILS   - iterated local search started from the decoder's LPT seed (dev only)
* DRGreedy - the decoder's deterministic LPT seeds alone (version 2): no search at all
* HeurLS   - best classical list schedule plus the same budgeted local search (version 2):
             a strong baseline that uses neither random keys nor the decoder
"""
from __future__ import annotations

import numpy as np

from .common import floor_decode
from .heuristics import MCT, MaxMin, MinMin
from .proposed import DRGWO


class RKGA(DRGWO):
    name = "RKGA"

    def __init__(self, n_elite=2, n_mut=2, rho=0.7, **kw):
        super().__init__(**kw)
        self.n_elite, self.n_mut, self.rho = int(n_elite), int(n_mut), rho

    def _run_rk(self, prob, rng, ls_budget):
        n, pop = prob.n, self.pop
        dim = self._dim(n)
        X, F = self._initial_population(prob, rng, dim)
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
            keys = rng.random((self.n_seeds, self._dim(n)))
            self._seed_keys(prob, keys)
            if self.mode == 4:
                keys[:, 2 * n + 1:2 * n + 5] = 0.5
                keys[:, 2 * n + 5] = 0.0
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
        dim = self._dim(n)
        X, F = self._initial_population(prob, rng, dim)
        V = np.zeros((pop, dim))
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

    def _run_direct(self, prob, rng, ls_budget):
        """Ablation (version 2): the same particle-swarm update on VM-index vectors in
        [0, m)^n decoded by flooring (no random keys, no decoder during the search),
        keeping the decoder-built seeds, SPT sequencing and the local search.  The
        velocity limit is the same fraction of the coordinate range as for the keys."""
        n, m, pop = prob.n, prob.m, self.pop
        ub = m - 1e-9
        X = rng.uniform(0.0, m, (pop, n))
        if self.seeding:
            keys = rng.random((self.n_seeds, self._dim(n)))
            self._seed_keys(prob, keys)
            if self.mode == 4:
                keys[:, 2 * n + 1:2 * n + 5] = 0.5
                keys[:, 2 * n + 5] = 0.0
            X[:self.n_seeds] = self._decode(prob, keys) + 0.5
        F = prob.evaluate(floor_decode(X, m))
        V = np.zeros((pop, n))
        vmax = self.vmax * m
        pb, pf = X.copy(), F.copy()
        while prob.remaining() > ls_budget:
            k = min(pop, prob.remaining() - ls_budget)
            g = int(np.argmin(pf))
            r1, r2 = rng.random((pop, n)), rng.random((pop, n))
            V = self.w * V + self.c1 * r1 * (pb - X) + self.c2 * r2 * (pb[g] - X)
            np.clip(V, -vmax, vmax, out=V)
            X = np.clip(X + V, 0.0, ub)
            F = np.full(pop, np.inf)
            F[:k] = prob.evaluate(floor_decode(X[:k], m))[:k]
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
        keys = rng.random((1, self._dim(n)))
        self._seed_keys(prob, keys)
        if self.mode == 4:
            keys[:, 2 * n + 1:2 * n + 5] = 0.5
            keys[:, 2 * n + 5] = 0.0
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


class DRGreedy(DRGWO):
    """The deterministic part of the decoder framework: the LPT-priority seeds are decoded
    greedily (choice keys 0) under the seed thresholds and the best one is returned.  It
    costs ``n_seeds`` evaluations and uses no random number, so it is reported as a
    deterministic heuristic.  The gap between this method and DR-BRKGA is what the
    population search and the local search add."""
    name = "DR-Greedy"
    stochastic = False

    def __init__(self, **kw):
        kw.setdefault("ls_frac", 0.0)
        super().__init__(**kw)

    def run(self, prob, rng):
        if self.scale == "bounds":
            prob.core.set_scale(prob.inst.bounds[:4])
        if self._v2:
            k = self._n_seeded()
            keys = np.zeros((k, self._dim(prob.n)))
            self._seed_population(prob, keys, np.full(k, np.inf))
            return
        keys = np.zeros((self.n_seeds, 2 * prob.n + 1))
        self._seed_keys(prob, keys)
        prob.evaluate(self._decode(prob, keys))


class HeurLS:
    """Strong decoder-free baseline: the best of the MCT, Min-Min and Max-Min schedules
    under the common fitness (three evaluations) is improved by the bottleneck local
    search of the C core with the rest of the budget.  With ``kick`` > 0 the search
    restarts from a perturbed copy of the best schedule every ``ls_chunk`` evaluations
    (iterated local search)."""
    name = "HeurLS"
    stochastic = True

    def __init__(self, sequencing="spt", p_bott=0.5, p_swap=0.3, p_guide=0.0, ls_chunk=0,
                 kick=0):
        self.sequencing = sequencing
        self.p_bott, self.p_swap, self.p_guide = p_bott, p_swap, p_guide
        self.ls_chunk, self.kick = int(ls_chunk), int(kick)

    def run(self, prob, rng):
        inst = prob.inst
        starts = np.vstack([h().schedule(inst)[0] for h in (MCT, MinMin, MaxMin)])
        F = prob.evaluate(starts.astype(np.int32))
        cur_a, cur_f = prob.best_a.copy(), prob.best_f
        chunk = self.ls_chunk if (self.ls_chunk > 0 and self.kick > 0) else prob.remaining()
        while not prob.exhausted():
            cur_a, cur_f = prob.local_search(cur_a, cur_f, chunk,
                                             seed=int(rng.integers(0, 2**63 - 1)),
                                             p_bott=self.p_bott, p_swap=self.p_swap,
                                             p_guide=self.p_guide)
            if prob.exhausted() or self.kick <= 0:
                break
            b = prob.best_a.copy()
            for _ in range(self.kick):
                b[rng.integers(prob.n)] = rng.integers(prob.m)
            cur_a, cur_f = b, prob.evaluate(b[None, :])[0]
