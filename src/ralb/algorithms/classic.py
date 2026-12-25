"""Classic metaheuristic baselines with the conventional direct encoding.

The reference paper compares against ABC [Kruekaew & Kimpan], PSO [Devaraj et al.] and
GA [Makasarwala & Hazari] without reporting their settings.  We use textbook versions
(Karaboga & Basturk 2007; Kennedy & Eberhart 1995 with Clerc-Kennedy constants;
an elitist GA) and tune a small grid for each on development instances only.

Encoding: GA works on integer VM indices; PSO, ABC and GWO on continuous positions in
[0, m) decoded by flooring (one dimension per task).
"""
from __future__ import annotations

import numpy as np

from .common import Leaders, floor_decode, gwo_step


class GA:
    name = "GA"
    stochastic = True

    def __init__(self, pop=10, pc=0.9, pm_scale=1.0, tour=2, replacement="plus"):
        self.pop, self.pc, self.pm_scale, self.tour = int(pop), pc, pm_scale, int(tour)
        self.replacement = replacement

    def _tournament(self, F, k, rng):
        cand = rng.integers(0, F.size, size=(k, self.tour))
        return cand[np.arange(k), np.argmin(F[cand], axis=1)]

    def run(self, prob, rng):
        n, m, pop = prob.n, prob.m, self.pop
        pm = self.pm_scale / n
        P = rng.integers(0, m, size=(pop, n)).astype(np.int32)
        F = prob.evaluate(P)
        while not prob.exhausted():
            k = min(pop, prob.remaining())
            p1 = P[self._tournament(F, k, rng)]
            p2 = P[self._tournament(F, k, rng)]
            cx = (rng.random(k) < self.pc)[:, None] & (rng.random((k, n)) < 0.5)
            C = np.where(cx, p2, p1)
            mut = rng.random((k, n)) < pm
            if mut.any():
                C = np.where(mut, rng.integers(0, m, size=(k, n)), C)
            C = C.astype(np.int32)
            FC = prob.evaluate(C)
            if self.replacement == "plus" or k < pop:
                allP = np.vstack([P, C])
                allF = np.concatenate([F, FC])
                keep = np.argsort(allF, kind="stable")[:pop]
                P, F = allP[keep], allF[keep]
            else:  # generational replacement with one elite
                e = int(np.argmin(F))
                if FC.min() > F[e]:
                    w = int(np.argmax(FC))
                    C[w], FC[w] = P[e], F[e]
                P, F = C, FC


class PSO:
    name = "PSO"
    stochastic = True

    def __init__(self, pop=10, w=0.729, c1=1.49445, c2=1.49445, vmax_frac=0.2, w_end=None):
        self.pop, self.w, self.c1, self.c2 = int(pop), w, c1, c2
        self.vmax_frac, self.w_end = vmax_frac, w_end

    def run(self, prob, rng):
        n, m, pop = prob.n, prob.m, self.pop
        ub = m - 1e-9
        vmax = self.vmax_frac * m
        X = rng.uniform(0.0, m, (pop, n))
        V = np.zeros((pop, n))
        F = prob.evaluate(floor_decode(X, m))
        pb, pf = X.copy(), F.copy()
        T = max(1, (prob.budget - pop) // pop)
        t = 0
        while not prob.exhausted():
            wt = self.w if self.w_end is None else self.w + (self.w_end - self.w) * min(t / T, 1.0)
            g = int(np.argmin(pf))
            r1, r2 = rng.random((pop, n)), rng.random((pop, n))
            V = wt * V + self.c1 * r1 * (pb - X) + self.c2 * r2 * (pb[g] - X)
            np.clip(V, -vmax, vmax, out=V)
            X = np.clip(X + V, 0.0, ub)
            F = prob.evaluate(floor_decode(X, m))
            imp = F < pf
            pb[imp], pf[imp] = X[imp], F[imp]
            t += 1


class ABC:
    name = "ABC"
    stochastic = True

    def __init__(self, sn=10, limit=50):
        self.sn, self.limit = int(sn), int(limit)

    @staticmethod
    def _neighbours(X, idx, rng, ub):
        sn, n = X.shape
        k = idx.size
        partner = rng.integers(0, sn - 1, size=k)
        partner += (partner >= idx)
        dim = rng.integers(0, n, size=k)
        phi = rng.uniform(-1.0, 1.0, size=k)
        V = X[idx].copy()
        V[np.arange(k), dim] = X[idx, dim] + phi * (X[idx, dim] - X[partner, dim])
        np.clip(V, 0.0, ub, out=V)
        return V

    @staticmethod
    def _greedy(X, F, trial, idx, V, FV):
        for r, i in enumerate(idx):
            if FV[r] < F[i]:
                X[i], F[i], trial[i] = V[r], FV[r], 0
            else:
                trial[i] += 1

    def run(self, prob, rng):
        n, m, sn = prob.n, prob.m, self.sn
        ub = m - 1e-9
        X = rng.uniform(0.0, m, (sn, n))
        F = prob.evaluate(floor_decode(X, m))
        trial = np.zeros(sn, dtype=np.int64)
        allidx = np.arange(sn)
        while not prob.exhausted():
            V = self._neighbours(X, allidx, rng, ub)                    # employed bees
            self._greedy(X, F, trial, allidx, V, prob.evaluate(floor_decode(V, m)))
            if prob.exhausted():
                break
            q = 1.0 / (1.0 + F)                                           # onlooker bees
            sel = rng.choice(sn, size=sn, p=q / q.sum())
            V = self._neighbours(X, sel, rng, ub)
            self._greedy(X, F, trial, sel, V, prob.evaluate(floor_decode(V, m)))
            if prob.exhausted():
                break
            s = int(np.argmax(trial))                                     # scout bee
            if trial[s] > self.limit:
                X[s] = rng.uniform(0.0, m, n)
                F[s] = prob.evaluate(floor_decode(X[s:s + 1], m))[0]
                trial[s] = 0


class GWO:
    """Standard Grey Wolf Optimizer (Mirjalili et al. 2014), direct encoding."""
    name = "GWO"
    stochastic = True

    def __init__(self, pop=10, c_fixed=None, a_power=1.0):
        self.pop = int(pop)
        self.c_fixed = c_fixed
        self.a_power = a_power

    def decode(self, prob, X, rng):
        return floor_decode(X, prob.m)

    def init_positions(self, prob, rng):
        return rng.uniform(0.0, prob.m, (self.pop, prob.n))

    def run(self, prob, rng):
        m, pop = prob.m, self.pop
        ub = m - 1e-9
        X = self.init_positions(prob, rng)
        F = prob.evaluate(self.decode(prob, X, rng))
        L = Leaders(X.shape[1])
        L.update(X, F)
        L.fill_missing()
        T = max(1, (prob.budget - pop) // pop)
        t = 0
        while not prob.exhausted():
            a = max(0.0, 2.0 * (1.0 - min(t / T, 1.0) ** self.a_power))
            X = np.clip(gwo_step(X, L.pos, a, rng, self.c_fixed), 0.0, ub)
            F = prob.evaluate(self.decode(prob, X, rng))
            L.update(X, F)
            t += 1


class NSGA2:
    """NSGA-II (Deb et al. 2002) on integer VM-index vectors: fast non-dominated sorting,
    crowding distance, binary tournament on (rank, crowding), uniform crossover and
    random-reset mutation.  The five objectives are makespan, mean response time, cost,
    failure exposure (minimised) and utilisation (maximised).  The algorithm never sees
    the scalar fitness; like every method, the run reports the evaluated schedule with
    the lowest fitness, so NSGA-II enters the scalar comparison with the best member of
    everything it evaluated."""
    name = "NSGA-II"
    stochastic = True

    def __init__(self, pop=20, pc=0.9, pm_scale=1.0):
        self.pop, self.pc, self.pm_scale = int(pop), pc, pm_scale

    @staticmethod
    def _objectives(mets):
        return np.column_stack([mets[:, 0], mets[:, 1], mets[:, 2], mets[:, 3], -mets[:, 4]])

    @staticmethod
    def _rank_crowd(Z):
        """Front index (0 = non-dominated) and crowding distance of every row of Z."""
        N = Z.shape[0]
        le = np.all(Z[:, None, :] <= Z[None, :, :], axis=2)
        lt = np.any(Z[:, None, :] < Z[None, :, :], axis=2)
        dom = le & lt                               # dom[a, b]: a dominates b
        n_dom = dom.sum(axis=0)
        rank = np.full(N, -1)
        r, left = 0, np.ones(N, dtype=bool)
        while left.any():
            front = left & (n_dom == 0)
            if not front.any():                     # numerical safeguard
                front = left
            rank[front] = r
            n_dom = n_dom - dom[front].sum(axis=0)
            n_dom[front] = -1
            left &= ~front
            r += 1
        crowd = np.zeros(N)
        for k in range(rank.max() + 1):
            idx = np.nonzero(rank == k)[0]
            if idx.size <= 2:
                crowd[idx] = np.inf
                continue
            for j in range(Z.shape[1]):
                o = idx[np.argsort(Z[idx, j], kind="stable")]
                span = Z[o[-1], j] - Z[o[0], j]
                crowd[o[0]] = crowd[o[-1]] = np.inf
                if span > 0:
                    crowd[o[1:-1]] += (Z[o[2:], j] - Z[o[:-2], j]) / span
        return rank, crowd

    def run(self, prob, rng):
        n, m, pop = prob.n, prob.m, self.pop
        pm = self.pm_scale / n
        P = rng.integers(0, m, size=(pop, n)).astype(np.int32)
        F, M = prob.evaluate(P, with_metrics=True)
        ok = np.isfinite(F)
        P, Z = P[ok], self._objectives(M[ok])
        rank, crowd = self._rank_crowd(Z)
        while not prob.exhausted():
            k = min(pop, prob.remaining())
            N = P.shape[0]
            a, b = rng.integers(0, N, size=(2, 2 * k))
            win = np.where((rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b])),
                           a, b)
            p1, p2 = P[win[:k]], P[win[k:]]
            cx = (rng.random(k) < self.pc)[:, None] & (rng.random((k, n)) < 0.5)
            C = np.where(cx, p2, p1)
            mut = rng.random((k, n)) < pm
            if mut.any():
                C = np.where(mut, rng.integers(0, m, size=(k, n)), C)
            C = C.astype(np.int32)
            FC, MC = prob.evaluate(C, with_metrics=True)
            ok = np.isfinite(FC)
            allP = np.vstack([P, C[ok]])
            allZ = np.vstack([Z, self._objectives(MC[ok])])
            r, c = self._rank_crowd(allZ)
            keep = np.lexsort((-c, r))[:pop]        # by front, then by larger crowding
            P, Z = allP[keep], allZ[keep]
            rank, crowd = self._rank_crowd(Z)
