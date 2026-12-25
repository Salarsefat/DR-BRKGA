"""Certified lower bounds on the log-ratio fitness of any schedule of an instance.

The fitness of a schedule S (Eq. 13 of the manuscript) depends on S only through five
aggregates: the makespan z = max_j F_j, the total busy time T = sum_j F_j, the cost
C = sum_j c_j F_j, the failure exposure E = sum_j lam_j F_j and the mean response time,

    F(S) = w1 ln(z/MS*) + w2 ln(RT/RT*) + w3 ln(C/C*) + w4 ln(E/FE*) + w5 ln(m z / T).

Relaxation (:class:`FitnessBound`).  Fix the VM of some tasks (possibly none); they load
the VMs with f0_j seconds.  The remaining work W' is treated as divisible, so the busy
times of every schedule that extends the partial assignment lie in

    Q_z = { F = f0 + F' : F' >= 0,  sum_j s_j F'_j = W',  F_j <= z },   z = makespan,

and its mean response time is at least RTlb = max(RT*, (SC*_rest + sum_fixed p_i) / n),
where SC*_rest is the optimal total completion time of the unfixed tasks alone (a fixed
task completes no earlier than its own processing time, and removing tasks delays none
of the others).  Hence, for every such schedule,

    F(S) >= min_z [ (w1 + w5) ln z + G(z) ] + w2 ln(RTlb / RT*) + const,
    G(z)  = min_{F in Q_z} [ w3 ln C(F) + w4 ln E(F) - w5 ln T(F) ].

G is computed exactly.  With prices affine in speed (c_j = a + b s_j, the model of the
manuscript) the cost is a function of T alone, C = a T + b W, so the objective depends
on F through (T, E) only and increases with E: its minimum lies on the lower boundary
of the projection of Q_z onto the (T, E) plane.  That boundary is a convex polygonal
curve whose vertices are fractional-knapsack solutions for the orderings of the VMs by
(mu + lam_j) / s_j, mu real; the orderings are enumerated once per instance, and on each
edge the objective is minimised in closed form (its stationarity condition is a
quadratic).  With other prices C(F) is replaced by its minimum over Q_z, which keeps the
bound valid.  G is non-increasing in z, so a makespan interval [z1, z2] is bounded from
below by (w1 + w5) ln z1 + G(z2), and a best-first bisection closes the gap.

Joint certificate (:func:`certify_joint`).  The relaxation above bounds the response
time by RT* whatever the busy times are, so it misses the conflict between short
response times (work spread over many VMs) and low failure exposure or cost (work
concentrated on few VMs).  The joint certificate restores it.  The plane of makespan z
and failure exposure e is covered by boxes [z1, z2] x [e1, e2]; every schedule whose
(z, E) falls in a box satisfies

    F(S) >= (w1 + w5) ln z1 + w4 ln e1 + w2 ln(RTlb(z2, e2) / RT*) + min_T psi(T) + const,

where RTlb(z2, e2) is the optimum of the position-indexed linear programme of
:func:`rt_cap_lp` with the load cap z2 and the additional row E(x) <= e2, psi(T) =
w3 ln C(T) - w5 ln T, and T ranges over the busy times of Q_z2 whose failure exposure is
at most e2.  Boxes are split best-first (one linear programme per split); the smallest
bound among the open boxes is a lower bound on the fitness of every schedule.

Branch and bound (:func:`certify`).  A best-first search that fixes the VM of the longest
tasks one at a time and bounds each node with the first relaxation; a complete assignment
is scored exactly, so with an unlimited budget it returns the exact optimum (used in the
tests).  On the instances of the study it raised the bound very little and is not part
of the reported certificate.

tests/test_bounds.py checks all three functions against exact optima found by enumeration.
"""
from __future__ import annotations

import heapq
import itertools

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .instance import Instance, rt_opt, water_level

_SAFE = 1e-9          # subtracted from every reported bound (floating-point slack)


# ----------------------------------------------------------- response-time LP
def rt_cap_lp(inst: Instance, cap: float, ecap: float | None = None,
              tmin: float | None = None) -> float:
    """Lower bound on the mean response time of any schedule whose makespan is at most
    ``cap`` and, if ``ecap`` is given, whose failure exposure is at most ``ecap``: the
    linear relaxation of the position-indexed formulation of Q|| sum C_j with a load cap.
    x[i, j, q] = 1 if task i is the q-th task from the end on VM j; it then contributes
    q * w_i / s_j to the total completion time (shortest-first order is optimal on every
    VM for a given assignment) and lam_j w_i / s_j to the failure exposure.  Positions
    that no schedule within the load cap can use are left out, which keeps the programme
    a relaxation.  ``tmin`` adds the row T(x) >= tmin on the total busy time (a high
    utilisation needs work on slow VMs, which lengthens response times).  Returns ``inf``
    if no fractional assignment meets the caps.

    With the load cap alone the optimum stays within 0.1% of RT* on the development
    instances, even at cap = MS*: fractional tasks evade the conflict between a tight
    makespan and short response times.  The failure-exposure row is what makes the bound
    bite, because lowering the exposure concentrates work on few VMs."""
    w, s = inst.w, inst.s
    n, m = inst.n, inst.m
    cum = np.cumsum(np.sort(w))
    qmax = np.searchsorted(cum, cap * s * (1 + 1e-12), side="right")
    qmax = np.minimum(qmax, n).astype(int)
    if qmax.sum() < n:
        return float("inf")
    cols_c, r_task, r_slot, c_slot, r_load, v_load, v_fe = [], [], [], [], [], [], []
    off, slot = 0, 0
    ar = np.arange(n)
    for j in range(m):
        Q = int(qmax[j])
        if Q == 0:
            continue
        p = w / s[j]
        cols_c.append(np.outer(np.arange(1, Q + 1), p).ravel())        # q-major, then i
        r_task.append(np.tile(ar, Q))
        r_slot.append(slot + np.repeat(np.arange(Q), n))
        c_slot.append(off + np.arange(Q * n))
        r_load.append(np.full(Q * n, j))
        v_load.append(np.tile(p, Q))
        v_fe.append(np.tile(inst.lam[j] * p, Q))
        off += Q * n
        slot += Q
    cols = np.concatenate(c_slot)
    nv = off
    A_eq = sparse.csr_matrix((np.ones(nv), (np.concatenate(r_task), cols)), shape=(n, nv))
    A_slot = sparse.csr_matrix((np.ones(nv), (np.concatenate(r_slot), cols)), shape=(slot, nv))
    A_load = sparse.csr_matrix((np.concatenate(v_load), (np.concatenate(r_load), cols)),
                               shape=(m, nv))
    rows, rhs = [A_slot, A_load], [np.ones(slot), np.full(m, cap)]
    if ecap is not None:
        rows.append(sparse.csr_matrix(np.concatenate(v_fe)[None, :]))
        rhs.append(np.array([ecap]))
    if tmin is not None:
        rows.append(sparse.csr_matrix(-np.concatenate(v_load)[None, :]))
        rhs.append(np.array([-tmin]))
    res = linprog(np.concatenate(cols_c), A_ub=sparse.vstack(rows, format="csr"),
                  b_ub=np.concatenate(rhs),
                  A_eq=A_eq, b_eq=np.ones(n), bounds=(0, None), method="highs")
    if res.status == 2:
        return float("inf")
    if res.status != 0:
        raise RuntimeError(f"rt_cap_lp: solver status {res.status}: {res.message}")
    return float(res.fun) * (1.0 - 1e-9) / n


# ------------------------------------------------------------- relaxation
def _vm_orderings(s: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """All orderings of the VMs by (mu + lam_j) / s_j as mu runs over the reals (rows).
    VMs of equal speed keep the order of their failure rates for every mu; two VMs of
    different speed swap at mu = (lam_k s_j - lam_j s_k) / (s_k - s_j)."""
    m = s.size
    j, k = np.triu_indices(m, 1)
    d = s[k] - s[j]
    ok = d != 0
    brk = np.unique((lam[k[ok]] * s[j[ok]] - lam[j[ok]] * s[k[ok]]) / d[ok])
    rows = [np.lexsort((lam, -s)), np.lexsort((lam, s))]     # mu -> +inf and mu -> -inf
    if brk.size:
        span = max(float(brk[-1] - brk[0]), float(np.max(np.abs(brk))), 1e-12)
        mids = np.concatenate([[brk[0] - span], 0.5 * (brk[1:] + brk[:-1]), [brk[-1] + span]])
        tie = np.argsort(np.argsort(lam, kind="stable"), kind="stable")   # rank of lam
        for mu in mids:
            rows.append(np.lexsort((tie, (mu + lam) / s)))
    return np.unique(np.array(rows), axis=0)


def _lower_hull(T: np.ndarray, E: np.ndarray):
    """Lower convex hull of the points (T, E), as arrays sorted by T."""
    o = np.lexsort((E, T))
    T, E = T[o], E[o]
    keep = np.ones(T.size, dtype=bool)                       # lowest E for each T
    keep[1:] = T[1:] > T[:-1]
    T, E = T[keep], E[keep]
    if T.size <= 2:
        return T, E
    hT, hE = [], []
    for t, e in zip(T.tolist(), E.tolist()):
        while len(hT) >= 2 and (hE[-1] - hE[-2]) * (t - hT[-2]) >= (e - hE[-2]) * (hT[-1] - hT[-2]):
            hT.pop()
            hE.pop()
        hT.append(t)
        hE.append(e)
    return np.array(hT), np.array(hE)


class FitnessBound:
    """Relaxation bound for one instance and one weight vector (see the module text)."""

    def __init__(self, inst: Instance, weights):
        if inst.ready is not None:
            raise ValueError("the bound is implemented for the static batch (no ready times)")
        self.inst = inst
        self.w1, self.w2, self.w3, self.w4, self.w5 = (
            float(x) for x in np.asarray(weights, dtype=float)[:5])
        self.s, self.c, self.lam = inst.s, inst.c, inst.lam
        self.m, self.n = inst.m, inst.n
        self.W = float(inst.w.sum())
        self.MSs, self.RTs, self.Cs, self.FEs = (float(x) for x in inst.bounds[:4])
        A = np.column_stack([np.ones(self.m), self.s])
        coef, *_ = np.linalg.lstsq(A, self.c, rcond=None)
        self.affine = bool(np.max(np.abs(A @ coef - self.c)) <= 1e-12 * np.max(np.abs(self.c))
                           and coef[0] >= 0)
        self.a, self.bW = float(coef[0]), float(coef[1]) * self.W
        self.orders = _vm_orderings(self.s, self.lam)
        self.s_o = self.s[self.orders]
        self.lam_o = self.lam[self.orders]
        self.o_cost = np.argsort(self.c / self.s, kind="stable")
        self.const = (-self.w1 * np.log(self.MSs) - self.w3 * np.log(self.Cs)
                      - self.w4 * np.log(self.FEs) + self.w5 * np.log(self.m))
        self.desc = np.argsort(-inst.w, kind="stable")       # branching order: longest first
        self._sc_rest: dict[int, float] = {}

    def sc_rest(self, L: int) -> float:
        """Optimal total completion time of the tasks that remain after the L longest."""
        v = self._sc_rest.get(L)
        if v is None:
            rest = self.inst.w[self.desc[L:]]
            v = rt_opt(rest, self.s) * rest.size if rest.size else 0.0
            self._sc_rest[L] = v
        return v

    def _G(self, z, f0, Wrem, T0, E0, C0):
        """min over Q_z of w3 ln C + w4 ln E - w5 ln T (inf if Q_z is empty)."""
        cap = self.s * np.maximum(z - f0, 0.0)               # work each VM can still take
        if cap.sum() < Wrem * (1 - 1e-13):
            return np.inf
        if Wrem > 0:
            cap_o = cap[self.orders]
            before = np.cumsum(cap_o, axis=1) - cap_o
            fill = np.clip(Wrem - before, 0.0, cap_o) / self.s_o
            hT, hE = _lower_hull(T0 + fill.sum(axis=1), E0 + (self.lam_o * fill).sum(axis=1))
        else:
            hT, hE = np.array([T0]), np.array([E0])
        w3, w4, w5, a, bW = self.w3, self.w4, self.w5, self.a, self.bW
        if self.affine:
            cconst = None
        else:                                                # decoupled cost: still valid
            co = cap[self.o_cost]
            before = np.cumsum(co) - co
            fill = np.clip(Wrem - before, 0.0, co) / self.s[self.o_cost]
            cconst = C0 + float((self.c[self.o_cost] * fill).sum())

        def phi(Tv, Ev):
            v = -w5 * np.log(Tv)
            if w3:
                v = v + w3 * np.log(a * Tv + bW if cconst is None else cconst)
            if w4:
                v = v + w4 * np.log(Ev)
            return v

        best = float(np.min(phi(hT, hE)))                    # vertices
        if hT.size > 1:                                      # interior stationary points
            T1, E1 = hT[:-1], hE[:-1]
            dT, dE = np.diff(hT), np.diff(hE)
            if cconst is None:
                c0, c1 = a * T1 + bW, a * dT
                A2 = w3 * a * dT * (dE * dT) + w4 * dE * (c1 * dT) - w5 * dT * (c1 * dE)
                B2 = (w3 * a * dT * (E1 * dT + T1 * dE) + w4 * dE * (c0 * dT + c1 * T1)
                      - w5 * dT * (c0 * dE + c1 * E1))
                C2 = w3 * a * dT * (E1 * T1) + w4 * dE * (c0 * T1) - w5 * dT * (c0 * E1)
            else:
                A2 = np.zeros_like(dT)
                B2 = (w4 - w5) * dE * dT
                C2 = w4 * dE * T1 - w5 * dT * E1
            sc = np.maximum(np.maximum(np.abs(A2), np.abs(B2)), np.abs(C2))
            sc[sc == 0] = 1.0
            A2, B2, C2 = A2 / sc, B2 / sc, C2 / sc
            quad = np.abs(A2) > 1e-14
            with np.errstate(divide="ignore", invalid="ignore"):
                disc = B2 * B2 - 4 * A2 * C2
                sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
                roots = (np.where(quad, (-B2 + sq) / (2 * A2), np.nan),
                         np.where(quad, (-B2 - sq) / (2 * A2), np.nan),
                         np.where(~quad & (np.abs(B2) > 1e-14), -C2 / B2, np.nan))
            for r in roots:
                ok = np.isfinite(r) & (r > 0.0) & (r < 1.0)
                if ok.any():
                    t = r[ok]
                    best = min(best, float(np.min(phi(T1[ok] + t * dT[ok], E1[ok] + t * dE[ok]))))
        return best

    def t_range(self, z: float, ecap: float):
        """Interval of total busy times of Q_z whose failure exposure is at most ``ecap``
        (None if empty).  It is an interval because the smallest exposure for a given T
        is a convex function of T."""
        cap = self.s * z
        if cap.sum() < self.W * (1 - 1e-13):
            return None
        cap_o = cap[self.orders]
        before = np.cumsum(cap_o, axis=1) - cap_o
        fill = np.clip(self.W - before, 0.0, cap_o) / self.s_o
        hT, hE = _lower_hull(fill.sum(axis=1), (self.lam_o * fill).sum(axis=1))
        ok = hE <= ecap
        if not ok.any():
            return None
        i0, i1 = int(np.argmax(ok)), int(len(ok) - 1 - np.argmax(ok[::-1]))
        Ta, Tb = float(hT[i0]), float(hT[i1])
        if i0 > 0:                                   # crossing on the edge left of i0
            Ta = hT[i0 - 1] + (hT[i0] - hT[i0 - 1]) * (hE[i0 - 1] - ecap) / (hE[i0 - 1] - hE[i0])
        if i1 < len(ok) - 1:                         # crossing on the edge right of i1
            Tb = hT[i1] + (hT[i1 + 1] - hT[i1]) * (ecap - hE[i1]) / (hE[i1 + 1] - hE[i1])
        return float(Ta), float(Tb)

    def psi_min(self, z: float, ecap: float, t1: float | None = None,
                t2: float | None = None) -> float:
        """min of w3 ln C - w5 ln T over the busy times of Q_z whose failure exposure is at
        most ``ecap`` and which lie in [t1, t2] if given (inf if there is none)."""
        rng = self.t_range(z, ecap)
        if rng is None:
            return np.inf
        Ta, Tb = rng
        if t1 is not None:
            Ta = max(Ta, t1)
        if t2 is not None:
            Tb = min(Tb, t2)
        if Ta > Tb * (1 + 1e-12):
            return np.inf
        Tb = max(Tb, Ta)
        cap = self.s * z
        w3, w5, a, bW = self.w3, self.w5, self.a, self.bW
        if not self.affine:                          # decoupled cost bound
            co = cap[self.o_cost]
            bf = np.cumsum(co) - co
            cmin = float((self.c[self.o_cost] * np.clip(self.W - bf, 0.0, co)
                          / self.s[self.o_cost]).sum())
            return float((w3 * np.log(cmin) if w3 else 0.0) - w5 * np.log(Tb))
        cand = [Ta, Tb]
        if a > 0 and w3 != w5 and bW > 0:            # stationary point of psi
            t0 = w5 * bW / (a * (w3 - w5))
            if Ta < t0 < Tb:
                cand.append(t0)
        return float(min((w3 * np.log(a * t + bW) if w3 else 0.0) - w5 * np.log(t) for t in cand))

    def bound(self, f0=None, depth: int = 0, fixed_p: float = 0.0, eps: float = 2e-5,
              max_iter: int = 400):
        """Lower bound on the fitness of every schedule that extends a partial assignment
        with fixed loads ``f0`` (seconds per VM) of the ``depth`` longest tasks, whose
        processing times sum to ``fixed_p``.  Returns (bound, makespan ratio at the
        relaxed optimum)."""
        f0 = np.zeros(self.m) if f0 is None else np.asarray(f0, dtype=float)
        Wrem = max(self.W - float((self.s * f0).sum()), 0.0)
        if Wrem < 1e-9 * self.W:
            Wrem = 0.0
        T0, E0, C0 = float(f0.sum()), float((self.lam * f0).sum()), float((self.c * f0).sum())
        rt_lb = self.RTs
        if self.w2 > 0:
            rt_lb = max(self.RTs, (self.sc_rest(depth) + fixed_p) / self.n)
        base = self.const + (self.w2 * np.log(rt_lb / self.RTs) if self.w2 > 0 else 0.0)
        wz = self.w1 + self.w5
        # smallest makespan of any completion: bound MS*, fixed loads, room for the rest
        zlo = max(self.MSs, float(f0.max()))
        if Wrem > 0:
            zlo = max(zlo, water_level(Wrem, self.s, f0))
        zhi = max(zlo, float(np.max(f0 + Wrem / self.s)))    # all remaining work on one VM

        def G(z):
            return self._G(z, f0, Wrem, T0, E0, C0)

        g_hi = G(zhi)
        if not np.isfinite(g_hi):
            zhi *= 1 + 1e-9
            g_hi = G(zhi)
            if not np.isfinite(g_hi):
                raise RuntimeError("fitness bound: empty relaxation at the largest makespan")
        ub, zbest = wz * np.log(zhi) + g_hi, zhi
        g_lo = G(zlo)
        if np.isfinite(g_lo) and wz * np.log(zlo) + g_lo < ub:
            ub, zbest = wz * np.log(zlo) + g_lo, zlo
        lb = wz * np.log(zlo) + g_hi                         # valid for the whole range
        if wz > 0.0 and zhi > zlo * (1 + 1e-12):
            heap = [(lb, zlo, zhi, g_hi)]
            for _ in range(max_iter):
                lb, z1, z2, g2 = heap[0]
                if ub - lb <= eps:
                    break
                zm = float(np.sqrt(z1 * z2))
                if not (z1 < zm < z2):
                    break
                heapq.heappop(heap)
                gm = G(zm)
                if np.isfinite(gm):
                    v = wz * np.log(zm) + gm
                    if v < ub:
                        ub, zbest = v, zm
                    heapq.heappush(heap, (wz * np.log(z1) + gm, z1, zm, gm))
                # an empty Q_zm means that no schedule has a makespan in [z1, zm]
                heapq.heappush(heap, (wz * np.log(zm) + g2, zm, z2, g2))
            lb = heap[0][0]
        return float(min(lb, ub) + base - _SAFE), zbest / self.MSs

    def exact(self, vm_of_desc) -> float:
        """Exact fitness of a complete assignment given in branching order (longest task
        first), with every VM running its tasks shortest first."""
        inst = self.inst
        a = np.empty(self.n, dtype=int)
        a[self.desc] = np.asarray(vm_of_desc, dtype=int)
        p = inst.w / inst.s[a]
        F = np.bincount(a, weights=p, minlength=self.m)
        sumC = 0.0
        for j in range(self.m):
            pj = np.sort(p[a == j])
            sumC += float(np.cumsum(pj).sum())
        z, T = float(F.max()), float(F.sum())
        return float(self.w1 * np.log(z / self.MSs) + self.w2 * np.log(sumC / self.n / self.RTs)
                     + self.w3 * np.log(float((inst.c * F).sum()) / self.Cs)
                     + self.w4 * np.log(float((inst.lam * F).sum()) / self.FEs)
                     + self.w5 * np.log(self.m * z / T))


def fitness_lower_bound(inst: Instance, weights, eps: float = 2e-5) -> dict:
    """Root relaxation: a lower bound on the fitness of every schedule of ``inst``."""
    fb = FitnessBound(inst, weights)
    lb, zr = fb.bound(eps=eps)
    return {"lb": lb, "z_ratio": zr, "affine_prices": fb.affine,
            "orderings": int(fb.orders.shape[0])}


def certify(inst: Instance, weights, incumbent: float, max_nodes: int = 2000,
            eps: float = 1e-4, tol: float = 1e-7, max_depth: int | None = None) -> dict:
    """Best-first branch and bound on the VM of the longest tasks.

    ``incumbent`` is the fitness of a known schedule (an upper bound on the optimum).
    Returns ``lb`` with F(S) >= lb for every schedule S; ``gap`` = incumbent - lb, the
    logarithm of the factor by which the weighted geometric mean of the five QoS ratios
    of the incumbent could still be improved; ``proved`` if the incumbent is optimal
    within ``tol``; ``root_lb``, the relaxation without any fixed task; and the number of
    node bounds computed."""
    fb = FitnessBound(inst, weights)
    n, m = inst.n, inst.m
    max_depth = n if max_depth is None else min(int(max_depth), n)
    root, _ = fb.bound(eps=min(eps, 2e-5))
    out = {"root_lb": float(root), "affine_prices": fb.affine}
    if root >= incumbent - tol or max_nodes <= 1:
        lb = min(root, incumbent)
        out.update(lb=float(lb), gap=float(max(incumbent - lb, 0.0)),
                   proved=bool(root >= incumbent - tol), nodes=1, depth=0)
        return out
    tick = itertools.count()
    heap = [(root, next(tick), 0, np.zeros(m), 0.0, ())]
    closed = np.inf                        # smallest bound among nodes that cannot be split
    nodes, deepest = 1, 0
    p_desc = inst.w[fb.desc][:, None] / inst.s[None, :]
    while heap and nodes < max_nodes:
        if heap[0][0] >= min(incumbent - tol, closed):
            break                          # no open node can lower the certificate further
        lb, _, depth, f0, fp, path = heapq.heappop(heap)
        if depth >= max_depth:
            closed = min(closed, lb)
            continue
        deepest = max(deepest, depth + 1)
        for j in range(m):
            g0 = f0.copy()
            g0[j] += p_desc[depth, j]
            if depth + 1 == n:             # complete assignment: exact value
                child = fb.exact(path + (j,)) - _SAFE
                nodes += 1
                closed = min(closed, max(child, lb))
                continue
            child, _ = fb.bound(g0, depth + 1, fp + p_desc[depth, j], eps=eps)
            nodes += 1
            child = max(child, lb)         # a child's bound is never below its parent's
            if child < incumbent - tol:
                heapq.heappush(heap, (child, next(tick), depth + 1, g0,
                                      fp + p_desc[depth, j], path + (j,)))
    open_min = heap[0][0] if heap else np.inf
    lb = min(open_min, closed, incumbent)
    out.update(lb=float(lb), gap=float(max(incumbent - lb, 0.0)),
               proved=bool(lb >= incumbent - tol), nodes=int(nodes), depth=int(deepest))
    return out


def certify_joint(inst: Instance, weights, incumbent: float, max_lps: int = 150,
                  tol: float = 1e-4, split_t: bool = True) -> dict:
    """Joint certificate: best-first subdivision of the space of makespan z, failure
    exposure e and (with ``split_t``) total busy time t.  Every schedule whose aggregates
    fall in a box [z1, z2] x [e1, e2] x [t1, t2] satisfies

        F(S) >= (w1 + w5) ln z1 + w4 ln e1 + w2 ln(RTlb / RT*) + psi_min + const,

    where RTlb is the optimum of :func:`rt_cap_lp` with load cap z2, exposure cap e2 and
    busy time at least t1, and psi_min is the minimum of w3 ln C(T) - w5 ln T over the
    busy times in [t1, t2] that Q_z2 attains with an exposure of at most e2.

    Returns ``lb`` with F(S) >= lb for every schedule S, ``gap`` = incumbent - lb,
    ``root_lb`` (the relaxation without the response-time programme, which the result
    never falls below) and the number of linear programmes solved."""
    fb = FitnessBound(inst, weights)
    root, _ = fb.bound()
    out = {"root_lb": float(root), "affine_prices": fb.affine}
    w1, w2, w3, w4, w5 = fb.w1, fb.w2, fb.w3, fb.w4, fb.w5
    if w2 <= 0 or root >= incumbent - tol or max_lps <= 0:
        lb = min(root, incumbent)
        out.update(lb=float(lb), gap=float(max(incumbent - lb, 0.0)), lps=0, boxes=1)
        return out
    wz = w1 + w5
    const = fb.const
    zlo, zhi = fb.MSs, float(fb.W / fb.s.min())
    elo, ehi = fb.FEs, float(fb.W * np.max(fb.lam / fb.s))
    tlo, thi = float(fb.W / fb.s.max()), float(fb.W / fb.s.min())
    use_e = w4 > 0
    use_t = bool(split_t) and (w5 > 0 or w3 > 0)
    cache: dict[tuple, float] = {}
    n_lp = 0

    def wt_width(t1, t2):                            # variation of psi over [t1, t2]
        v = w5 * np.log(t2 / t1)
        if w3 and fb.affine:
            v += w3 * np.log((fb.a * t2 + fb.bW) / (fb.a * t1 + fb.bW))
        return v

    def rt_term(z2, e2, t1):
        nonlocal n_lp
        key = (z2, e2, t1)
        v = cache.get(key)
        if v is None:
            # at the outer edges of the domain the caps are slack and are left out
            ecap = e2 if (use_e and e2 < ehi) else None
            tmin = t1 if (use_t and t1 > tlo) else None
            rt = rt_cap_lp(inst, z2, ecap, tmin)
            n_lp += 1
            v = np.inf if not np.isfinite(rt) else w2 * np.log(max(rt, fb.RTs) / fb.RTs)
            cache[key] = v
        return v

    def box_lb(z1, z2, e1, e2, t1, t2):
        ps = fb.psi_min(z2, e2 if use_e else np.inf, t1 if use_t else None,
                        t2 if use_t else None)
        if not np.isfinite(ps):
            return np.inf
        r = rt_term(z2, e2, t1)
        if not np.isfinite(r):
            return np.inf
        return wz * np.log(z1) + (w4 * np.log(e1) if use_e else 0.0) + r + ps + const - _SAFE

    tick = itertools.count()
    b0 = box_lb(zlo, zhi, elo, ehi, tlo, thi)
    heap = [(max(b0, root), next(tick), zlo, zhi, elo, ehi, tlo, thi)]
    while heap and n_lp < max_lps:
        lb, _, z1, z2, e1, e2, t1, t2 = heap[0]
        if lb >= incumbent - tol:
            break
        heapq.heappop(heap)
        dz = wz * np.log(z2 / z1)
        de = w4 * np.log(e2 / e1) if use_e else 0.0
        dt = wt_width(t1, t2) if use_t else 0.0
        if max(dz, de, dt) < 1e-7:                   # cannot be refined further
            heapq.heappush(heap, (lb, next(tick), z1, z2, e1, e2, t1, t2))
            break
        if dz >= de and dz >= dt:
            zm = float(np.sqrt(z1 * z2))
            kids = [(z1, zm, e1, e2, t1, t2), (zm, z2, e1, e2, t1, t2)]
        elif de >= dt:
            em = float(np.sqrt(e1 * e2))
            kids = [(z1, z2, e1, em, t1, t2), (z1, z2, em, e2, t1, t2)]
        else:
            tm = float(np.sqrt(t1 * t2))
            kids = [(z1, z2, e1, e2, t1, tm), (z1, z2, e1, e2, tm, t2)]
        for k in kids:
            v = max(box_lb(*k), lb)                  # a box is never below its parent
            if np.isfinite(v) and v < incumbent - tol:
                heapq.heappush(heap, (v, next(tick), *k))
    lb = min(heap[0][0], incumbent) if heap else incumbent
    lb = max(lb, min(root, incumbent))
    out.update(lb=float(lb), gap=float(max(incumbent - lb, 0.0)), lps=int(n_lp),
               boxes=int(len(heap)))
    return out
