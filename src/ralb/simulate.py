"""Pure-Python reference implementations used to test the C core.

These follow the same execution model as ``_core.c`` but are written as plainly as
possible (no vectorisation) so that they can be checked by eye.
"""
from __future__ import annotations

import math

import numpy as np


def py_eval(inst, assign, order, weights, fitness="v2"):
    n, m = inst.n, inst.m
    ft = [0.0] * m
    sumC = cost = fe = 0.0
    for i in order:
        j = int(assign[i])
        t = inst.w[i] / inst.s[j]
        ft[j] += t
        sumC += ft[j]
        cost += inst.c[j] * t
        fe += inst.lam[j] * t
    ms = max(ft)
    tb = sum(ft)
    util = tb / (m * ms)
    di = (max(ft) - min(ft)) / (tb / m)
    rt = sumC / n
    b, wt = inst.bounds, weights
    if fitness == "v1":
        fit = (wt[0] * ms / b[0] + wt[1] * rt / b[1] + wt[2] * cost / b[2] + wt[3] * fe / b[3]
               + wt[4] / util)
    else:
        fit = (wt[0] * math.log(ms / b[0]) + wt[1] * math.log(rt / b[1])
               + wt[2] * math.log(cost / b[2]) + wt[3] * math.log(fe / b[3])
               - wt[4] * math.log(util))
    return fit, np.array([ms, rt, cost, fe, util, di, tb, math.exp(-fe)])


def py_decode(inst, x, tau, th_lo, th_hi, guard, mode, weights, scale=None, fitness="v2"):
    n, m = inst.n, inst.m
    b, wt = inst.bounds, weights
    sc = b if scale is None else scale
    pri = np.asarray(x[:n])
    order = sorted(range(n), key=lambda i: (-pri[i], i))       # stable, descending
    cho = x[n:2 * n]
    g = min(max(x[2 * n], 0.0), 1.0)
    psi = (th_lo + g * (th_hi - th_lo)) * b[0]
    ft = [0.0] * m
    cnt = [0] * m
    M = B = 0.0
    a = [0] * n
    for i in order:
        cap = max(psi, M)
        scores = {}
        for allow_all in (False, True):
            for j in range(m):
                t = inst.w[i] / inst.s[j]
                fin = ft[j] + t
                if guard and not allow_all and fin > cap:
                    continue
                if mode == 0:
                    v = fin
                else:
                    dms = max(0.0, fin - M)
                    v = (wt[0] * dms / sc[0] + wt[1] * (cnt[j] + 1) * t / (n * sc[1])
                         + wt[2] * inst.c[j] * t / sc[2] + wt[3] * inst.lam[j] * t / sc[3])
                    if mode == 2 and B > 0 and M > 0:
                        if fitness == "v1":
                            v += wt[4] * m * (max(fin, M) / (B + t) - M / B)
                        else:
                            v += wt[4] * (math.log(max(fin, M) / M) - math.log((B + t) / B))
                scores[j] = v
            if scores or not guard:
                break
        elig = list(scores)                       # VM index order, as in C
        best, worst = min(scores.values()), max(scores.values())
        if tau <= 0 or len(elig) == 1:
            chosen = elig[0]
            for j in elig[1:]:
                if scores[j] < scores[chosen]:
                    chosen = j
        else:
            lim = best + tau * (worst - best)
            rcl = [j for j in elig if scores[j] <= lim]
            rcl = sorted(rcl, key=lambda j: scores[j])   # stable like insertion sort
            pos = min(int(max(cho[i], 0.0) * len(rcl)), len(rcl) - 1)
            chosen = rcl[pos]
        t = inst.w[i] / inst.s[chosen]
        ft[chosen] += t
        cnt[chosen] += 1
        M = max(M, ft[chosen])
        B += t
        a[i] = chosen
    return np.array(a, dtype=np.int32)


def expected_time_with_restart(t: float, lam: float, repair: float) -> float:
    """E[completion time] of a t-second job under Poisson(lam) failures with restart
    from scratch and a fixed repair time after each failure."""
    if lam <= 0:
        return t
    return (1.0 / lam + repair) * math.expm1(lam * t)
