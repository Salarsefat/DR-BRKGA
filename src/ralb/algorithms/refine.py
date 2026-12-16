"""DR-BRKGA with a second, refinement stage (second study phase).

Stage 1 is DR-BRKGA (decoder-based BRKGA, SPT sequencing, LPT seeds), optionally run with
internal objective weights that differ from the reporting weights.  Stage 2 spends the
rest of the budget on moves from the stage-1 schedule S1 with one of two acceptance rules:

``accept="fc"``   lower failure exposure or cost and raise neither, while the service
                  metrics stay within tolerances of S1:
                  MS <= (1 + d_ms) MS(S1), RT <= (1 + d_rt) RT(S1), U >= (1 - d_u) U(S1);
``accept="pareto"``  improve at least one of the five metrics and worsen none (a Pareto
                  improvement of the current schedule, so no metric ever gets worse).

Moves are guided by the per-instruction failure rate lambda_j / s_j and price c_j / s_j of
the VMs (work flows from risky, expensive VMs to safe, cheap ones) and by the bottleneck
VM.  Every evaluated candidate counts as one fitness evaluation; the schedule returned is
the final stage-2 schedule.
"""
from __future__ import annotations

import numpy as np

from ..core import CoreInstance
from ..problem import reference_scale
from .alternatives import RKGA

_MIN = (0, 1, 2, 3)   # metric indices to minimise: makespan, RT, cost, FE; index 4 (U) is maximised


class RKGARefine(RKGA):
    name = "DR-BRKGA-RC"

    def __init__(self, cr_frac=0.4, accept="fc", d_ms=0.02, d_rt=0.02, d_u=0.02,
                 p_swap_cr=0.3, p_bott_cr=0.3, internal_weights=None, **kw):
        kw.setdefault("ls_frac", 0.0)
        super().__init__(**kw)
        self.cr_frac, self.accept = float(cr_frac), accept
        self.d_ms, self.d_rt, self.d_u = float(d_ms), float(d_rt), float(d_u)
        self.p_swap_cr, self.p_bott_cr = float(p_swap_cr), float(p_bott_cr)
        self.internal_weights = internal_weights

    # ------------------------------------------------------------------ run
    def run(self, prob, rng):
        cr_budget = int(round(self.cr_frac * prob.budget))
        ls_budget = int(round(self.ls_frac * prob.budget)) if self.ls_frac > 0 else 0
        if self.internal_weights is not None:
            self._stage1_internal(prob, rng, ls_budget + cr_budget)
        else:
            self._run_rk(prob, rng, ls_budget + cr_budget)
        if ls_budget > 0 and prob.best_a is not None and self.internal_weights is None:
            prob.local_search(prob.best_a, prob.best_f, min(ls_budget, prob.remaining() - cr_budget),
                              seed=int(rng.integers(0, 2**63 - 1)), p_bott=self.p_bott,
                              p_swap=self.p_swap, p_guide=self.p_guide)
        self._refine(prob, rng, prob.remaining())

    # ------------------------------------------- stage 1 with internal weights
    def _stage1_internal(self, prob, rng, reserve):
        """BRKGA whose selection uses the internal weights; evaluations are counted in prob."""
        inst = prob.inst
        core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, self.internal_weights,
                            fitness=prob.fitness)
        core.set_scale(reference_scale(inst, core))
        n, pop = prob.n, self.pop
        dim = 2 * n + 1
        dec = lambda X: core.decode(X, self.tau, self.th_lo, self.th_hi, self.guard, self.mode)

        def evaluate(A):
            k = min(A.shape[0], prob.remaining() - reserve)
            f = np.full(A.shape[0], np.inf)
            if k > 0:
                f[:k] = core.eval_pop(A[:k], prob.order)
                prob.used += k
            return f
        X = rng.random((pop, dim))
        if self.seeding:
            self._seed_keys(prob, X)
        A = dec(X)
        F = evaluate(A)
        best = int(np.argmin(F))
        best_a, best_f = A[best].copy(), F[best]
        ne, nm = self.n_elite, self.n_mut
        while prob.remaining() > reserve:
            o = np.argsort(F, kind="stable")
            E, NE = X[o[:ne]], X[o[ne:]]
            kids = pop - ne - nm
            Mut = rng.random((nm, dim))
            pa = E[rng.integers(0, ne, kids)]
            pb = NE[rng.integers(0, NE.shape[0], kids)]
            Kids = np.where(rng.random((kids, dim)) < self.rho, pa, pb)
            new = np.vstack([Mut, Kids])
            An = dec(new)
            Fn = evaluate(An)
            k = int(np.argmin(Fn))
            if Fn[k] < best_f:
                best_a, best_f = An[k].copy(), Fn[k]
            X = np.vstack([E, new])
            F = np.concatenate([F[o[:ne]], Fn])
        prob.best_a = best_a.astype(np.int32)
        prob.best_f = float(prob.core.eval_one(best_a, prob.order)[0])
        prob.best_order = np.array(prob.order, dtype=np.int32)

    # --------------------------------------------------------------- stage 2
    def _better(self, met2, met, lim):
        if self.accept == "pareto":
            no_worse = all(met2[k] <= met[k] for k in _MIN) and met2[4] >= met[4]
            some_better = any(met2[k] < met[k] for k in _MIN) or met2[4] > met[4]
            return no_worse and some_better
        ms_max, rt_max, u_min = lim
        return (met2[0] <= ms_max and met2[1] <= rt_max and met2[4] >= u_min
                and met2[3] <= met[3] and met2[2] <= met[2] and (met2[3] < met[3] or met2[2] < met[2]))

    def _refine(self, prob, rng, budget):
        core, inst = prob.core, prob.inst
        order = prob.order
        a = np.array(prob.best_a, dtype=np.int32)
        f, met = core.eval_one(a, order)
        lim = ((1 + self.d_ms) * met[0], (1 + self.d_rt) * met[1], (1 - self.d_u) * met[4])
        w, s, c, lam = inst.w, inst.s, inst.c, inst.lam
        m, n = len(s), len(w)
        risk, price = lam / s, c / s
        score = risk / risk.mean() + price / price.mean()
        p_ij = w[:, None] / s[None, :]
        idx = np.arange(n)
        F = np.bincount(a, weights=p_ij[idx, a], minlength=m)
        used, tries = 0, 0
        while used < budget and prob.remaining() > 0 and tries < 50 * max(budget, 1):
            tries += 1
            b2 = a.copy()
            if rng.random() < self.p_bott_cr:
                # take a task off the bottleneck VM and give it to the VM where it ends earliest
                src = int(np.argmax(F))
                tasks = np.flatnonzero(a == src)
                if tasks.size == 0:
                    continue
                i = int(rng.choice(tasks))
                fin = F + p_ij[i]
                fin[src] = np.inf
                tgt = int(np.argmin(fin))
                b2[i] = tgt
            else:
                occupied = np.flatnonzero(np.bincount(a, minlength=m) > 0)
                ws = score[occupied] - score.min() + 1e-9
                src = int(rng.choice(occupied, p=ws / ws.sum()))
                tasks = np.flatnonzero(a == src)
                i = int(rng.choice(tasks))
                safer = np.flatnonzero(score < score[src])
                if safer.size == 0:
                    continue
                if rng.random() >= self.p_swap_cr:
                    room = safer[F[safer] + p_ij[i, safer] <= lim[0]]
                    if room.size == 0:
                        continue
                    wt = score[src] - score[room]
                    b2[i] = int(rng.choice(room, p=wt / wt.sum()))
                else:
                    tgt = int(rng.choice(safer))
                    short = np.flatnonzero((a == tgt) & (w < w[i]))
                    if short.size == 0:
                        continue
                    k = int(rng.choice(short))
                    b2[i], b2[k] = tgt, src
            f2, met2 = core.eval_one(b2, order)
            used += 1
            prob.used += 1
            if self._better(met2, met, lim):
                a, f, met = b2, f2, met2
                F = np.bincount(a, weights=p_ij[idx, a], minlength=m)
        prob.best_a = a.copy()
        prob.best_f = float(f)
        prob.best_order = np.array(order, dtype=np.int32)


class RKGAAnchor(RKGARefine):
    """Hybrid: the reference's reliability-aware GWO (repair of Sefati et al.) runs for a
    share of the budget and supplies an anchor schedule; DR-BRKGA then runs, and the last
    stage moves its best schedule towards one that is at least as good as the anchor in
    every metric (sum of relative shortfalls -> 0), then keeps only Pareto-improving moves.
    """
    name = "DR-BRKGA-H"

    def __init__(self, anchor_frac=0.2, anchor_pick="fitness", ref_params=None, objective="shortfall",
                 scales=(0.03, 0.10, 0.003, 0.05, 0.03), **kw):
        kw.setdefault("cr_frac", 0.3)
        super().__init__(**kw)
        self.anchor_frac, self.anchor_pick = float(anchor_frac), anchor_pick
        # "shortfall": reach the anchor, then Pareto/fitness moves; "cheb": maximise the
        # smallest margin over the anchor, each metric's margin divided by its scale
        self.objective, self.scales = objective, np.asarray(scales, dtype=float)
        self.ref_params = dict(ref_params or {"c_fixed": 1.49445, "writeback": True,
                                              "alpha": 1, "beta": 1, "gamma": 1, "maxtt": 4.0})

    def run(self, prob, rng):
        from ..problem import Problem
        from .reference import GWORef
        b_anchor = int(round(self.anchor_frac * prob.budget))
        sub = Problem(prob.inst, prob.weights, "fcfs", budget=b_anchor, fitness=prob.fitness)
        GWORef(**self.ref_params).run(sub, rng)
        prob.used += sub.used
        _, am = prob.core.eval_one(sub.best_a, prob.order)    # anchor metrics under SPT order
        self._anchor = am.copy()
        cr_budget = int(round(self.cr_frac * prob.budget))
        self._run_rk(prob, rng, cr_budget)
        if self.objective == "cheb":
            self._cheb(prob, rng, prob.remaining())
        else:
            self._toward_anchor(prob, rng, prob.remaining())

    def _margin(self, met):
        anc = self._anchor
        rel = np.array([(anc[0] - met[0]) / anc[0], (anc[1] - met[1]) / anc[1],
                        (anc[2] - met[2]) / anc[2], (anc[3] - met[3]) / anc[3],
                        (met[4] - anc[4]) / anc[4]])
        return float(np.min(rel / self.scales))

    def _cheb(self, prob, rng, budget):
        """Maximise the smallest scaled margin over the anchor (Chebyshev local search)."""
        core, inst = prob.core, prob.inst
        order = prob.order
        a = np.array(prob.best_a, dtype=np.int32)
        f, met = core.eval_one(a, order)
        phi = self._margin(met)
        w, s, c, lam = inst.w, inst.s, inst.c, inst.lam
        m, n = len(s), len(w)
        risk, price = lam / s, c / s
        score = risk / risk.mean() + price / price.mean()
        p_ij = w[:, None] / s[None, :]
        idx = np.arange(n)
        F = np.bincount(a, weights=p_ij[idx, a], minlength=m)
        used, tries = 0, 0
        while used < budget and prob.remaining() > 0 and tries < 50 * max(budget, 1):
            tries += 1
            b2 = a.copy()
            u = rng.random()
            if u < 0.35:
                src = int(np.argmax(F))
                tasks = np.flatnonzero(a == src)
                if tasks.size == 0:
                    continue
                i = int(rng.choice(tasks))
                fin = F + p_ij[i]
                fin[src] = np.inf
                b2[i] = int(np.argmin(fin))
            elif u < 0.8:
                occupied = np.flatnonzero(np.bincount(a, minlength=m) > 0)
                ws = score[occupied] - score.min() + 1e-9
                src = int(rng.choice(occupied, p=ws / ws.sum()))
                i = int(rng.choice(np.flatnonzero(a == src)))
                safer = np.flatnonzero(score < score[src])
                if safer.size == 0:
                    continue
                wt = score[src] - score[safer]
                b2[i] = int(rng.choice(safer, p=wt / wt.sum()))
            else:
                i, k = rng.integers(0, n, 2)
                if a[i] == a[k]:
                    continue
                b2[i], b2[k] = a[k], a[i]
            f2, met2 = core.eval_one(b2, order)
            used += 1
            prob.used += 1
            phi2 = self._margin(met2)
            if phi2 > phi + 1e-15 or (phi2 >= phi and f2 < f):
                a, f, met, phi = b2, f2, met2, phi2
                F = np.bincount(a, weights=p_ij[idx, a], minlength=m)
        prob.best_a = a.copy()
        prob.best_f = float(f)
        prob.best_order = np.array(order, dtype=np.int32)

    @staticmethod
    def _shortfall(met, anc):
        d = sum(max(0.0, (met[k] - anc[k]) / anc[k]) for k in _MIN)
        return d + max(0.0, (anc[4] - met[4]) / anc[4])

    def _toward_anchor(self, prob, rng, budget):
        core, inst = prob.core, prob.inst
        order = prob.order
        anc = self._anchor
        a = np.array(prob.best_a, dtype=np.int32)
        f, met = core.eval_one(a, order)
        d = self._shortfall(met, anc)
        w, s, c, lam = inst.w, inst.s, inst.c, inst.lam
        m, n = len(s), len(w)
        risk, price = lam / s, c / s
        score = risk / risk.mean() + price / price.mean()
        p_ij = w[:, None] / s[None, :]
        idx = np.arange(n)
        F = np.bincount(a, weights=p_ij[idx, a], minlength=m)
        used, tries = 0, 0
        while used < budget and prob.remaining() > 0 and tries < 50 * max(budget, 1):
            tries += 1
            b2 = a.copy()
            u = rng.random()
            if u < 0.35:                                   # relieve the bottleneck
                src = int(np.argmax(F))
                tasks = np.flatnonzero(a == src)
                if tasks.size == 0:
                    continue
                i = int(rng.choice(tasks))
                fin = F + p_ij[i]
                fin[src] = np.inf
                b2[i] = int(np.argmin(fin))
            elif u < 0.8:                                  # risky/expensive -> safe/cheap
                occupied = np.flatnonzero(np.bincount(a, minlength=m) > 0)
                ws = score[occupied] - score.min() + 1e-9
                src = int(rng.choice(occupied, p=ws / ws.sum()))
                i = int(rng.choice(np.flatnonzero(a == src)))
                safer = np.flatnonzero(score < score[src])
                if safer.size == 0:
                    continue
                wt = score[src] - score[safer]
                b2[i] = int(rng.choice(safer, p=wt / wt.sum()))
            else:                                          # random swap
                i, k = rng.integers(0, n, 2)
                if a[i] == a[k]:
                    continue
                b2[i], b2[k] = a[k], a[i]
            f2, met2 = core.eval_one(b2, order)
            used += 1
            prob.used += 1
            d2 = self._shortfall(met2, anc)
            if d > 0:
                ok = d2 < d - 1e-15 or (d2 <= d and f2 < f)
            else:
                ok = d2 == 0 and (self._better_all(met2, met) or f2 < f)
            if ok:
                a, f, met, d = b2, f2, met2, d2
                F = np.bincount(a, weights=p_ij[idx, a], minlength=m)
        prob.best_a = a.copy()
        prob.best_f = float(f)
        prob.best_order = np.array(order, dtype=np.int32)

    @staticmethod
    def _better_all(met2, met):
        no_worse = all(met2[k] <= met[k] for k in _MIN) and met2[4] >= met[4]
        return no_worse and (any(met2[k] < met[k] for k in _MIN) or met2[4] > met[4])
