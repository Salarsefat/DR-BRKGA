"""DR-GWO: decoder-based, reliability-aware Grey Wolf Optimizer (proposed method).

Components (each can be switched off for the ablation study):

1. Random-key encoding (``encoding="rk"``): a wolf is a vector in [0,1]^(2n+1) holding
   task priorities, restricted-candidate-list choice keys and a load-threshold gene.
   GWO moves wolves in this continuous space without any rounding.
2. Threshold-guarded, QoS-aware decoder (C core, ``ralb_decode``): tasks are placed in
   priority order; a VM is eligible only while its projected finish time stays below
   theta * MS* (theta in [th_lo, th_hi] is evolved), and eligible VMs are ranked by the
   marginal increase of the normalised fitness (makespan, SPT positional response-time
   cost, cost, failure exposure).  ``mode=0`` falls back to earliest completion time.
3. SPT sequencing (``sequencing="spt"``): cloudlets bound to a VM are submitted in
   shortest-processing-time order, which minimises that VM's total completion time for
   the given assignment (Smith's rule) without changing makespan, cost or reliability.
4. Seeding: two wolves start from LPT priorities (greedy choice keys) with a tight and a
   medium threshold.
5. Stagnation restart: when alpha has not improved for ``stall`` iterations, half of
   the next candidates are drawn around alpha (Gaussian, sd 0.15) or uniformly.
6. Budgeted bottleneck local search on the best schedule (``ls_frac`` of the budget).
7. Decoder scaling (``scale="reference"``): marginal scores are divided by the metrics of
   the LPT/ECT reference schedule (the linearisation of fitness v2); ``"bounds"``
   divides by the lower bounds instead (ablation).

Every decoded wolf and every local-search candidate counts as one fitness evaluation.
"""
from __future__ import annotations

import numpy as np

from .common import Leaders, floor_decode, gwo_step


class DRGWO:
    name = "DR-GWO"
    stochastic = True

    def __init__(self, pop=10, tau=0.05, th_lo=1.0, th_hi=1.5, guard=True, mode=1,
                 ls_frac=0.2, p_bott=0.5, p_swap=0.3, seeding=True, sequencing="spt",
                 stall=10, use_gwo=True, encoding="rk", a_power=1.0, n_seeds=2, p_guide=0.0,
                 scale="reference", g_off=2.0, mu_range=4.0, n_relin=0, seed_u=True):
        self.pop, self.tau, self.th_lo, self.th_hi = int(pop), tau, th_lo, th_hi
        self.guard, self.mode, self.ls_frac = guard, int(mode), ls_frac
        self.p_bott, self.p_swap, self.seeding = p_bott, p_swap, seeding
        self.sequencing, self.stall, self.use_gwo = sequencing, int(stall), use_gwo
        self.encoding, self.a_power, self.n_seeds = encoding, a_power, int(n_seeds)
        self.p_guide = p_guide
        self.scale = scale
        # version 2: a threshold gene above g_off switches the load guard off, so one
        # population holds tightly guarded and unguarded key vectors (g_off >= 1: version 1)
        self.g_off = float(g_off)
        # version 2, decoder mode 4: five more keys rescale the first-order coefficients
        # of the marginal score by factors in [1/mu_range, mu_range] (utilisation: [0, 2]);
        # n_relin seeds re-linearise the score around the best seed found so far; seed_u
        # adds a seed whose score includes the utilisation terms
        self.mu_range, self.n_relin, self.seed_u = float(mu_range), int(n_relin), bool(seed_u)

    # ------------------------------------------------------------ helpers
    def _decode(self, prob, X):
        return prob.core.decode(X, self.tau, self.th_lo, self.th_hi, self.guard, self.mode,
                                self.g_off, self.mu_range)

    def _dim(self, n):
        """Length of a key vector: priorities, choice keys, threshold gene and, in
        decoder mode 4, five trade-off genes."""
        return 2 * n + (6 if self.mode == 4 else 1)

    @property
    def _v2(self):
        return self.mode == 4 or self.n_relin > 0

    def _seed_specs(self):
        """(threshold gene, utilisation gene) of the LPT seeds of version 2."""
        specs = [(g, 0.0) for g in self._seed_genes()[:max(self.n_seeds, 0)]]
        if self.mode == 4 and self.seed_u:
            specs.append((0.0, 0.5))           # tight guard, exact first-order expansion
        return specs

    def _n_seeded(self):
        return len(self._seed_specs()) + self.n_relin if self._v2 else self.n_seeds

    def _seed_population(self, prob, X, F):
        """Version-2 seeding.  Rows 0..k-1 of X receive the LPT seeds and are evaluated
        (F is filled in); returns k.  The first seeds use the first-order coefficients of
        the reference schedule (all trade-off genes neutral).  Each further seed copies
        the best seed so far and re-linearises the score around it: its trade-off genes
        are set so that every coefficient is divided by the value that the metric takes
        in that seed's schedule instead of the reference value."""
        n = prob.n
        pri = prob.inst.w / prob.inst.w.max()
        specs = self._seed_specs()
        k = min(len(specs), X.shape[0], prob.remaining())
        for r, (g, gu) in enumerate(specs[:k]):
            X[r, :n] = pri
            X[r, n:2 * n] = 0.0
            X[r, 2 * n] = g
            if self.mode == 4:
                X[r, 2 * n + 1:2 * n + 5] = 0.5
                X[r, 2 * n + 5] = gu
        if k == 0:
            return 0
        f, mets = prob.evaluate(self._decode(prob, X[:k]), with_metrics=True)
        F[:k] = f
        mets = list(mets)
        if self.mode == 4:
            lr = 2.0 * np.log(self.mu_range)
            for _ in range(self.n_relin):
                if k >= X.shape[0] or prob.remaining() <= 0:
                    break
                b = int(np.argmin(F[:k]))
                X[k] = X[b]
                mu = prob.core.scl[:4] / np.maximum(mets[b][:4], 1e-300)
                X[k, 2 * n + 1:2 * n + 5] = np.clip(0.5 + np.log(mu) / lr, 0.0, 1.0)
                f, mt = prob.evaluate(self._decode(prob, X[k:k + 1]), with_metrics=True)
                F[k] = f[0]
                mets.append(mt[0])
                k += 1
        return k

    def _initial_population(self, prob, rng, dim):
        """Random key vectors with the seeds in the first rows, all evaluated."""
        X = rng.random((self.pop, dim))
        if self.seeding and self._v2:
            F = np.full(self.pop, np.inf)
            k = self._seed_population(prob, X, F)
            if k < self.pop:
                F[k:] = prob.evaluate(self._decode(prob, X[k:]))
            return X, F
        if self.seeding:                       # version 1: seeds overwritten, one batch
            self._seed_keys(prob, X)
        return X, prob.evaluate(self._decode(prob, X))

    def _seed_genes(self):
        """Threshold genes of the LPT seeds.  Version 1: theta = 1, 1.25 and 1.5.  With a
        guard-free band (g_off < 1): theta = 1, the middle of the range, then no guard."""
        if self.g_off < 1.0:
            return (0.0, 0.5 * self.g_off, 1.0)
        return (0.0, 0.5, 1.0)

    def _seed_keys(self, prob, X):
        n = prob.n
        pri = prob.inst.w / prob.inst.w.max()
        ths = self._seed_genes()
        for k in range(min(self.n_seeds, X.shape[0], len(ths))):
            X[k, :n] = pri
            X[k, n:2 * n] = 0.0
            X[k, 2 * n] = ths[k]

    def _ls(self, prob, rng):
        if self.ls_frac > 0 and prob.remaining() > 0 and prob.best_a is not None:
            prob.local_search(prob.best_a, prob.best_f, prob.remaining(),
                              seed=int(rng.integers(0, 2**63 - 1)),
                              p_bott=self.p_bott, p_swap=self.p_swap, p_guide=self.p_guide)

    # ---------------------------------------------------------------- run
    def run(self, prob, rng):
        if self.scale == "bounds":          # ablation: linearise with the bounds instead
            prob.core.set_scale(prob.inst.bounds[:4])
        ls_budget = int(round(self.ls_frac * prob.budget)) if self.ls_frac > 0 else 0
        if self.encoding == "direct":
            self._run_direct(prob, rng, ls_budget)
        else:
            self._run_rk(prob, rng, ls_budget)
        self._ls(prob, rng)

    def _run_rk(self, prob, rng, ls_budget):
        n, pop = prob.n, self.pop
        dim = self._dim(n)
        X, F = self._initial_population(prob, rng, dim)
        L = Leaders(dim)
        L.update(X, F)
        L.fill_missing()
        T = max(1, (prob.budget - ls_budget - pop) // pop)
        t, stall_cnt, best_prev = 0, 0, L.fa
        while prob.remaining() > ls_budget:
            k = min(pop, prob.remaining() - ls_budget)
            if self.use_gwo:
                a = max(0.0, 2.0 * (1.0 - (t / T) ** self.a_power))
                Xc = np.clip(gwo_step(X, L.pos, a, rng), 0.0, 1.0)
                if self.stall and stall_cnt >= self.stall:
                    h = pop // 2
                    idx = np.argsort(F)[-h:] if np.all(np.isfinite(F)) else np.arange(h)
                    loc = rng.random(h) < 0.5
                    Xc[idx] = np.where(loc[:, None],
                                       np.clip(L.pos[0] + rng.normal(0.0, 0.15, (h, dim)), 0, 1),
                                       rng.random((h, dim)))
                    stall_cnt = 0
            else:  # ablation: undirected random-key sampling with the same decoder
                Xc = rng.random((pop, dim))
            Fc = prob.evaluate(self._decode(prob, Xc[:k]))
            X = Xc
            F = np.full(pop, np.inf)
            F[:k] = Fc[:k]
            L.update(X[:k], F[:k])
            if L.fa < best_prev - 1e-12:
                best_prev, stall_cnt = L.fa, 0
            else:
                stall_cnt += 1
            t += 1

    def _run_direct(self, prob, rng, ls_budget):
        """Ablation: conventional floor encoding (GWO on [0, m)^n), keeping seeding,
        SPT and local search."""
        n, m, pop = prob.n, prob.m, self.pop
        ub = m - 1e-9
        X = rng.uniform(0.0, m, (pop, n))
        if self.seeding:
            keys = rng.random((self.n_seeds, self._dim(n)))
            self._seed_keys(prob, keys)
            if self.mode == 4:
                keys[:, 2 * n + 1:2 * n + 5] = 0.5
                keys[:, 2 * n + 5] = 0.0
            A0 = self._decode(prob, keys)
            X[:self.n_seeds] = A0 + 0.5
        F = prob.evaluate(floor_decode(X, m))
        L = Leaders(n)
        L.update(X, F)
        L.fill_missing()
        T = max(1, (prob.budget - ls_budget - pop) // pop)
        t = 0
        while prob.remaining() > ls_budget:
            k = min(pop, prob.remaining() - ls_budget)
            a = max(0.0, 2.0 * (1.0 - (t / T) ** self.a_power))
            X = np.clip(gwo_step(X, L.pos, a, rng), 0.0, ub)
            F = np.full(pop, np.inf)
            F[:k] = prob.evaluate(floor_decode(X[:k], m))[:k]
            L.update(X[:k], F[:k])
            t += 1
