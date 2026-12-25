"""The certified lower bound must never exceed the fitness of any schedule.

Small instances are solved exactly by enumerating every assignment (the shortest-first
order is optimal for each one), and the bound is compared with the true optimum under
several weight vectors, speed profiles and price models.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from ralb.bounds import FitnessBound, certify, certify_joint, fitness_lower_bound, rt_cap_lp
from ralb.core import CoreInstance
from ralb.instance import Instance, prices

WEIGHTS = [
    (0.2, 0.2, 0.2, 0.2, 0.2),
    (0.6, 0.1, 0.1, 0.1, 0.1),
    (0.1, 0.6, 0.1, 0.1, 0.1),
    (0.1, 0.1, 0.6, 0.1, 0.1),
    (0.1, 0.1, 0.1, 0.6, 0.1),
    (0.1, 0.1, 0.1, 0.1, 0.6),
    (0.0, 0.0, 0.0, 1.0, 0.0),
    (0.5, 0.5, 0.0, 0.0, 0.0),
]


def _instance(seed, n, speeds, affine=True):
    rng = np.random.default_rng(seed)
    s = np.array(speeds, dtype=float)
    w = np.round(rng.uniform(1000, 20000, n))
    lam = np.exp(rng.uniform(np.log(1e-4), np.log(2e-3), s.size))
    c = prices(s) if affine else prices(s) * rng.uniform(0.7, 1.4, s.size)
    return Instance(f"tiny{seed}", w, s, c, lam, np.arange(s.size))


def _optimum(inst, wt):
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, wt)
    A = np.array(list(itertools.product(range(inst.m), repeat=inst.n)), dtype=np.int32)
    f, mets = core.eval_pop(A, inst.spt, with_metrics=True)
    return float(f.min()), mets


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("speeds", [(5000, 2500, 1000), (5000, 5000, 2500, 1000), (3000, 3000)])
def test_bound_below_exact_optimum(seed, speeds):
    n = 9 if len(speeds) <= 3 else 7
    inst = _instance(seed, n, speeds)
    for wt in WEIGHTS:
        opt, _ = _optimum(inst, wt)
        res = fitness_lower_bound(inst, wt)
        assert res["lb"] <= opt + 1e-9, (wt, res["lb"], opt)
        assert res["affine_prices"]


@pytest.mark.parametrize("seed", range(4))
def test_bound_with_general_prices(seed):
    inst = _instance(100 + seed, 8, (5000, 2500, 1000), affine=False)
    for wt in WEIGHTS:
        opt, _ = _optimum(inst, wt)
        res = fitness_lower_bound(inst, wt)
        assert not res["affine_prices"]
        assert res["lb"] <= opt + 1e-9, (wt, res["lb"], opt)


@pytest.mark.parametrize("seed", range(4))
def test_rt_cap_lp_is_a_lower_bound(seed):
    """For every makespan cap the programme is below the best mean response time of the
    schedules that respect the cap, and without a binding cap it equals RT*."""
    inst = _instance(200 + seed, 8, (5000, 2500, 1000))
    _, mets = _optimum(inst, WEIGHTS[0])
    ms, rt = mets[:, 0], mets[:, 1]
    for ratio in (1.0, 1.05, 1.2, 1.6, 5.0):
        cap = ratio * inst.bounds[0]
        ok = ms <= cap * (1 + 1e-12)
        lp = rt_cap_lp(inst, cap)
        if ok.any():
            assert lp <= rt[ok].min() + 1e-9
    assert rt_cap_lp(inst, 50 * inst.bounds[0]) == pytest.approx(inst.bounds[1], rel=1e-6)


def test_bound_is_tight_on_identical_machines_single_metric():
    """One criterion only (makespan), identical VMs, equal tasks that divide evenly:
    the optimum equals the bound."""
    s = np.array([1000.0, 1000.0])
    w = np.full(8, 4000.0)
    inst = Instance("even", w, s, prices(s), np.array([1e-3, 1e-3]), np.arange(2))
    wt = (1.0, 0.0, 0.0, 0.0, 0.0)
    opt, _ = _optimum(inst, wt)
    res = fitness_lower_bound(inst, wt)
    assert opt == pytest.approx(0.0, abs=1e-12)
    assert res["lb"] == pytest.approx(opt, abs=1e-6)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("speeds", [(5000, 2500, 1000), (5000, 5000, 2500, 1000)])
def test_branch_and_bound_reaches_the_optimum(seed, speeds):
    """With an unlimited node budget the certificate equals the exact optimum, whether
    the incumbent is the optimum itself or a poor schedule; with a small budget it stays
    below the optimum and above the root relaxation."""
    n = 8 if len(speeds) <= 3 else 7
    inst = _instance(300 + seed, n, speeds)
    for wt in WEIGHTS[:6]:
        opt, _ = _optimum(inst, wt)
        full = certify(inst, wt, incumbent=opt, max_nodes=10**7)
        assert full["lb"] <= opt + 1e-9
        assert full["lb"] == pytest.approx(opt, abs=2e-6)
        assert full["proved"]
        poor = certify(inst, wt, incumbent=opt + 0.05, max_nodes=10**7)
        assert poor["lb"] == pytest.approx(opt, abs=2e-6)       # finds the true optimum
        assert not poor["proved"]
        small = certify(inst, wt, incumbent=opt, max_nodes=40)
        assert small["root_lb"] - 1e-9 <= small["lb"] <= opt + 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_node_bounds_hold_for_every_completion(seed):
    """The bound of a partial assignment is below the fitness of each of its completions."""
    inst = _instance(400 + seed, 8, (5000, 2500, 1000))
    for wt in (WEIGHTS[0], WEIGHTS[4], WEIGHTS[5]):
        fb = FitnessBound(inst, wt)
        core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, wt)
        A = np.array(list(itertools.product(range(inst.m), repeat=inst.n)), dtype=np.int32)
        f = core.eval_pop(A, inst.spt)
        top = fb.desc[:3]
        for fixed in itertools.product(range(inst.m), repeat=3):
            sel = np.all(A[:, top] == np.array(fixed), axis=1)
            f0 = np.zeros(inst.m)
            fp = 0.0
            for i, j in zip(top, fixed):
                f0[j] += inst.w[i] / inst.s[j]
                fp += inst.w[i] / inst.s[j]
            lb, _ = fb.bound(f0, 3, fp)
            assert lb <= f[sel].min() + 1e-9
            assert fb.exact(A[np.argmax(sel)][fb.desc]) == pytest.approx(f[np.argmax(sel)], abs=1e-10)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("speeds", [(5000, 2500, 1000), (5000, 5000, 2500, 1000)])
@pytest.mark.parametrize("split_t", [False, True])
def test_joint_certificate_below_exact_optimum(seed, speeds, split_t):
    """The joint certificate never exceeds the exact optimum, never falls below the root
    relaxation, and does not decrease when more linear programmes are allowed."""
    n = 9 if len(speeds) <= 3 else 7
    inst = _instance(500 + seed, n, speeds)
    for wt in WEIGHTS:
        opt, _ = _optimum(inst, wt)
        prev = -np.inf
        for lps in (0, 20, 120):
            r = certify_joint(inst, wt, incumbent=opt, max_lps=lps, split_t=split_t)
            assert r["lb"] <= opt + 1e-9, (wt, lps, r["lb"], opt)
            assert r["lb"] >= r["root_lb"] - 1e-9
            assert r["lb"] >= prev - 1e-9
            prev = r["lb"]


@pytest.mark.parametrize("seed", range(3))
def test_joint_certificate_with_poor_incumbent_and_general_prices(seed):
    inst = _instance(600 + seed, 8, (5000, 2500, 1000), affine=False)
    for wt in WEIGHTS[:6]:
        opt, _ = _optimum(inst, wt)
        r = certify_joint(inst, wt, incumbent=opt + 0.2, max_lps=150)
        assert r["lb"] <= opt + 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_rt_lp_with_exposure_and_busy_time_rows(seed):
    """The programme with a load cap, an exposure cap and a busy-time floor is below the
    best mean response time of the schedules that respect all three."""
    inst = _instance(700 + seed, 8, (5000, 2500, 1000))
    _, mets = _optimum(inst, WEIGHTS[0])
    ms, rt, fe, busy = mets[:, 0], mets[:, 1], mets[:, 3], mets[:, 6]
    rng = np.random.default_rng(seed)
    for _ in range(12):
        k = int(rng.integers(len(ms)))                # caps taken from a real schedule
        ok = (ms <= ms[k] * (1 + 1e-12)) & (fe <= fe[k] * (1 + 1e-12)) & (busy >= busy[k] * (1 - 1e-12))
        lp = rt_cap_lp(inst, ms[k], fe[k], busy[k])
        assert lp <= rt[ok].min() + 1e-9
