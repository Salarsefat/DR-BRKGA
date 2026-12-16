"""Correctness tests: C core vs pure-Python reference, bounds, budgets, invariants."""
import itertools
import math

import numpy as np
import pytest

from ralb import algorithms
from ralb.core import CoreInstance
from ralb.instance import Instance, make_instance, makespan_lb, rt_opt
from ralb.problem import DEFAULT_WEIGHTS, Problem
from ralb.simulate import expected_time_with_restart, py_decode, py_eval

W = np.array(DEFAULT_WEIGHTS)


def _inst(n=30, cluster="table2", dist="uniform", seed=7):
    return make_instance(f"t_{cluster}_{dist}_{n}_{seed}",
                         {"cluster": cluster, "dist": dist, "n": n, "seed": seed})


@pytest.mark.parametrize("cluster,n", [("table2", 25), ("table2", 80), ("scaled", 200)])
@pytest.mark.parametrize("seq", ["fcfs", "spt"])
@pytest.mark.parametrize("fitness", ["v1", "v2"])
def test_eval_matches_python(cluster, n, seq, fitness):
    inst = _inst(n, cluster)
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W, fitness=fitness)
    rng = np.random.default_rng(1)
    order = inst.spt if seq == "spt" else inst.fcfs
    A = rng.integers(0, inst.m, size=(20, n))
    fit, mets = core.eval_pop(A, order, with_metrics=True)
    for a, f, mt in zip(A, fit, mets):
        f2, mt2 = py_eval(inst, a, order, W, fitness=fitness)
        assert f == pytest.approx(f2, rel=1e-12)
        np.testing.assert_allclose(mt, mt2, rtol=1e-12)


@pytest.mark.parametrize("tau", [0.0, 0.1, 0.5])
@pytest.mark.parametrize("guard", [False, True])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("fitness", ["v1", "v2"])
def test_decode_matches_python(tau, guard, mode, fitness):
    inst = _inst(40)
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W, fitness=fitness)
    scale = inst.bounds[:4] * np.array([1.3, 1.7, 1.02, 3.1])     # arbitrary positive scale
    core.set_scale(scale)
    rng = np.random.default_rng(3)
    X = rng.random((15, 2 * inst.n + 1))
    A = core.decode(X, tau, 1.0, 1.5, guard, mode)
    for x, a in zip(X, A):
        np.testing.assert_array_equal(
            a, py_decode(inst, x, tau, 1.0, 1.5, guard, mode, W, scale=scale, fitness=fitness))


def test_v2_fitness_invariant_to_bounds():
    """Fitness v2 differences between schedules do not depend on the bound values."""
    inst = _inst(30)
    rng = np.random.default_rng(12)
    A = rng.integers(0, inst.m, size=(30, inst.n))
    c1 = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W)
    c2 = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds * np.array([2, 3, 5, 7, 1]), W)
    f1 = c1.eval_pop(A, inst.spt)
    f2 = c2.eval_pop(A, inst.spt)
    np.testing.assert_allclose(np.diff(f1), np.diff(f2), atol=1e-12)


def test_spt_minimises_per_vm_completion_sum():
    inst = _inst(12)
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W)
    rng = np.random.default_rng(5)
    a = rng.integers(0, inst.m, inst.n)
    _, m_spt = core.eval_one(a, inst.spt)
    for _ in range(50):
        _, m_rand = core.eval_one(a, rng.permutation(inst.n))
        assert m_spt[1] <= m_rand[1] + 1e-12          # mean response time
        assert m_spt[0] == pytest.approx(m_rand[0])   # makespan unchanged
        assert m_spt[2] == pytest.approx(m_rand[2])   # cost unchanged


def test_rt_opt_equals_brute_force():
    rng = np.random.default_rng(11)
    for _ in range(5):
        w = rng.uniform(1000, 20000, 6)
        s = np.array([5000.0, 2500.0, 1000.0])
        best = math.inf
        for a in itertools.product(range(3), repeat=6):
            ft = [0.0] * 3
            tot = 0.0
            for i in np.argsort(w):           # SPT on every machine
                ft[a[i]] += w[i] / s[a[i]]
                tot += ft[a[i]]
            best = min(best, tot / 6)
        assert rt_opt(w, s) == pytest.approx(best, rel=1e-12)


def test_bounds_hold():
    inst = _inst(50)
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W)
    rng = np.random.default_rng(2)
    A = rng.integers(0, inst.m, size=(500, inst.n))
    _, mets = core.eval_pop(A, inst.spt, with_metrics=True)
    assert np.all(mets[:, 0] >= inst.bounds[0] - 1e-9)
    assert np.all(mets[:, 1] >= inst.bounds[1] - 1e-9)
    assert np.all(mets[:, 2] >= inst.bounds[2] - 1e-15)
    assert np.all(mets[:, 3] >= inst.bounds[3] - 1e-15)
    assert makespan_lb(inst.w, inst.s) == inst.bounds[0]


def test_local_search_monotone_and_budgeted():
    inst = _inst(60)
    prob = Problem(inst, W, "spt", budget=300)
    rng = np.random.default_rng(4)
    a = rng.integers(0, inst.m, inst.n).astype(np.int32)
    f0 = prob.evaluate(a[None])[0]
    a2, f2 = prob.local_search(a, f0, 200, seed=9)
    assert f2 <= f0
    assert prob.used == 201
    f_check, _ = prob.core.eval_one(a2, inst.spt)
    assert f_check == pytest.approx(f2, rel=1e-12)
    conv = prob.convergence()
    assert np.all(np.diff(conv[:, 1]) <= 1e-15)


ABLATIONS = [("DR-BRKGA", {"encoding": "direct"}), ("DR-BRKGA", {"scale": "bounds"}),
             ("DR-GWO", {"use_gwo": False}), ("DR-BRKGA", {"mode": 0, "guard": False}),
             ("DR-BRKGA", {"ls_frac": 0.0, "seeding": False})]


@pytest.mark.parametrize("kind,params", [(k, {}) for k in algorithms.REGISTRY] + ABLATIONS)
def test_algorithms_respect_budget(kind, params):
    inst = _inst(30)
    algo = algorithms.make(kind, params)
    seq = getattr(algo, "sequencing", "fcfs")
    prob = Problem(inst, W, seq, budget=217)
    algo.run(prob, np.random.default_rng(0))
    assert prob.used <= 217
    if getattr(algo, "stochastic", True):
        assert prob.used == 217
    f, _ = prob.best_metrics()
    assert f == pytest.approx(prob.best_f, rel=1e-12)


def test_ref_decode_only_moves_from_overloaded():
    inst = _inst(40)
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W)
    rng = np.random.default_rng(8)
    X = rng.uniform(0, inst.m, (20, inst.n))
    A = core.ref_decode(X, seed=1)
    base = np.clip(np.floor(X).astype(int), 0, inst.m - 1)
    for x, a, a0 in zip(X, A, base):
        ft = np.bincount(a0, weights=inst.w / inst.s[a0], minlength=inst.m)
        L = ft / ft.max()
        cap = (L.mean() + L.std()) * ft.max()
        moved = np.nonzero(a != a0)[0]
        assert np.all(ft[a0[moved]] > cap)          # moved tasks came from overloaded VMs


def test_fault_sim_matches_expectation():
    inst = Instance("f", [5000.0] * 4, [1000.0, 2000.0], [1e-5, 1e-5], [0.02, 0.0], [0, 1])
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W)
    a = np.array([0, 0, 1, 1])
    out = core.fault_sim(a, inst.fcfs, reps=20000, repair=1.0, seed=3)
    exp_vm0 = 2 * expected_time_with_restart(5.0, 0.02, 1.0)
    vm1 = 2 * 2.5
    expected_ms_lower = max(exp_vm0, vm1)
    assert out[:, 0].mean() >= expected_ms_lower - 0.05
    assert abs(out[:, 0].mean() - exp_vm0) < 0.05 * exp_vm0 + 0.05
    zero = Instance("g", [5000.0] * 4, [1000.0, 2000.0], [1e-5, 1e-5], [0.0, 0.0], [0, 1])
    core0 = CoreInstance(zero.w, zero.s, zero.c, [0.0, 0.0], zero.bounds * 0 + 1, W)
    out0 = core0.fault_sim(a, zero.fcfs, reps=10, repair=1.0, seed=3)
    assert np.allclose(out0[:, 0], 10.0) and np.all(out0[:, 2] == 0)


def test_minmin_small_case():
    inst = Instance("mm", [3000.0, 1000.0, 2000.0], [1000.0, 2000.0], [1e-5, 1e-5],
                    [1e-4, 1e-4], [0, 1])
    a, order = algorithms.MinMin().schedule(inst)
    # completion times: task1 on VM1 = 0.5 first; then task2 VM1 -> 1.5, task0 VM1 -> 2.0
    assert order[0] == 1 and a[1] == 1
    assert set(order) == {0, 1, 2}
