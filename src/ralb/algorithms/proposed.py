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
                 scale="reference"):
        self.pop, self.tau, self.th_lo, self.th_hi = int(pop), tau, th_lo, th_hi
        self.guard, self.mode, self.ls_frac = guard, int(mode), ls_frac
        self.p_bott, self.p_swap, self.seeding = p_bott, p_swap, seeding
        self.sequencing, self.stall, self.use_gwo = sequencing, int(stall), use_gwo
        self.encoding, self.a_power, self.n_seeds = encoding, a_power, int(n_seeds)
        self.p_guide = p_guide
        self.scale = scale

    # ------------------------------------------------------------ helpers
    def _decode(self, prob, X):
        return prob.core.decode(X, self.tau, self.th_lo, self.th_hi, self.guard, self.mode)

    def _seed_keys(self, prob, X):
        n = prob.n
        pri = prob.inst.w / prob.inst.w.max()
        ths = (0.0, 0.5, 1.0)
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
        dim = 2 * n + 1
        X = rng.random((pop, dim))
        if self.seeding:
            self._seed_keys(prob, X)
        F = prob.evaluate(self._decode(prob, X))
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
            keys = rng.random((self.n_seeds, 2 * n + 1))
            self._seed_keys(prob, keys)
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
