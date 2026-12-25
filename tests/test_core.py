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


# ------------------------------------------------------------ version 2 of the core
@pytest.mark.parametrize("tau", [0.0, 0.2])
@pytest.mark.parametrize("g_off", [2.0, 0.8])
@pytest.mark.parametrize("mode", [1, 3, 4])
@pytest.mark.parametrize("with_ready", [False, True])
def test_decode_v2_matches_python(tau, g_off, mode, with_ready):
    """Modes 3 and 4, the guard-free band and VM ready times against the reference."""
    inst = _inst(40, seed=11)
    rng = np.random.default_rng(21)
    ready = rng.uniform(0.0, 4.0, inst.m) if with_ready else None
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W, ready=ready)
    scale = np.append(inst.bounds[:4] * np.array([1.3, 1.7, 1.02, 3.1]), 37.0)
    core.set_scale(scale)
    dim = 2 * inst.n + (6 if mode == 4 else 1)
    X = rng.random((25, dim))
    A = core.decode(X, tau, 1.0, 1.5, True, mode, g_off, 4.0)
    for x, a in zip(X, A):
        np.testing.assert_array_equal(
            a, py_decode(inst, x, tau, 1.0, 1.5, True, mode, W, scale=scale, ready=ready,
                         g_off=g_off, mu_range=4.0))


def test_mode4_contains_modes_1_and_3():
    """Neutral trade-off genes reproduce mode 1 (utilisation gene 0) and mode 3 (0.5)."""
    inst = _inst(50, seed=5)
    prob = Problem(inst, W, "spt")
    rng = np.random.default_rng(2)
    X = rng.random((20, 2 * inst.n + 1))
    X4 = np.hstack([X, np.full((20, 4), 0.5), np.zeros((20, 1))])
    np.testing.assert_array_equal(prob.core.decode(X, 0.05, 1.0, 1.5, True, 1),
                                  prob.core.decode(X4, 0.05, 1.0, 1.5, True, 4))
    X4[:, -1] = 0.5
    np.testing.assert_array_equal(prob.core.decode(X, 0.05, 1.0, 1.5, True, 3),
                                  prob.core.decode(X4, 0.05, 1.0, 1.5, True, 4))


@pytest.mark.parametrize("seq", ["fcfs", "spt"])
def test_eval_with_ready_times_matches_python(seq):
    inst0 = _inst(30, seed=9)
    rng = np.random.default_rng(6)
    ready = rng.uniform(0.0, 5.0, inst0.m)
    inst = Instance("r", inst0.w, inst0.s, inst0.c, inst0.lam, inst0.host, ready=ready)
    core = CoreInstance(inst.w, inst.s, inst.c, inst.lam, inst.bounds, W, ready=inst.ready)
    order = inst.spt if seq == "spt" else inst.fcfs
    A = rng.integers(0, inst.m, size=(20, inst.n))
    fit, mets = core.eval_pop(A, order, with_metrics=True)
    for a, f, mt in zip(A, fit, mets):
        f2, mt2 = py_eval(inst, a, order, W, ready=ready)
        assert f == pytest.approx(f2, rel=1e-12)
        np.testing.assert_allclose(mt, mt2, rtol=1e-12)
    # ready times only raise the makespan bound, and every schedule respects it
    assert inst.bounds[0] >= inst0.bounds[0]
    assert np.all(mets[:, 0] >= inst.bounds[0] - 1e-9)
    assert np.all(mets[:, 0] >= ready.max() - 1e-12)


def test_zero_ready_times_equal_the_static_batch():
    inst0 = _inst(30, seed=9)
    inst = Instance("z", inst0.w, inst0.s, inst0.c, inst0.lam, inst0.host,
                    ready=np.zeros(inst0.m))
    assert inst.ready is None
    np.testing.assert_array_equal(inst.bounds, inst0.bounds)


def test_nsga2_sorting_and_crowding():
    """Fronts and crowding distances of a hand-checked set of points (two objectives)."""
    Z = np.array([[1.0, 5.0], [2.0, 3.0], [4.0, 1.0],      # front 0
                  [2.0, 6.0], [3.0, 4.0], [5.0, 2.0],      # front 1
                  [6.0, 6.0]])                             # front 2
    rank, crowd = algorithms.NSGA2._rank_crowd(Z)
    np.testing.assert_array_equal(rank, [0, 0, 0, 1, 1, 1, 2])
    assert np.isinf(crowd[[0, 2, 3, 5, 6]]).all()
    assert crowd[1] == pytest.approx((4 - 1) / 3 + (5 - 1) / 4)
    assert crowd[4] == pytest.approx((5 - 2) / 3 + (6 - 2) / 4)


def test_v2_methods_are_deterministic_given_the_seed():
    inst = _inst(40, seed=3)
    for kind, params in [("DR-BRKGA", {"mode": 4, "g_off": 0.8, "n_seeds": 3, "n_relin": 2}),
                         ("DR-PSO", {"mode": 4, "g_off": 0.8, "n_seeds": 3, "n_relin": 2}),
                         ("DR-GWO", {"mode": 4, "g_off": 0.8, "n_seeds": 3, "n_relin": 2}),
                         ("HeurLS", {}), ("NSGA-II", {})]:
        out = []
        for _ in range(2):
            algo = algorithms.make(kind, params)
            prob = Problem(inst, W, getattr(algo, "sequencing", "spt"), budget=300)
            algo.run(prob, np.random.default_rng(5))
            assert prob.used == 300
            out.append(prob.best_f)
        assert out[0] == out[1]


def test_dr_greedy_v2_uses_no_random_numbers_and_few_evaluations():
    inst = _inst(60, seed=4)
    vals = []
    for seed in (1, 2):
        algo = algorithms.make("DR-Greedy", {"mode": 4, "g_off": 0.8, "n_seeds": 3, "n_relin": 3})
        prob = Problem(inst, W, "spt", budget=1010)
        algo.run(prob, np.random.default_rng(seed))
        assert prob.used == 7                       # 3 threshold seeds + 1 + 3 re-linearised
        vals.append(prob.best_f)
    assert vals[0] == vals[1]


# ------------------------------------------------------------ version 2: backlogs, streams
V2 = {"mode": 4, "g_off": 0.8, "n_seeds": 3, "mu_range": 8.0, "n_relin": 3}


def _backlog_inst(n=30, seed=5):
    i0 = _inst(n, seed=seed)
    r = np.array([0.0, 3.0, 0.0, 8.0, 1.0, 0.0, 20.0])
    return Instance("backlog", i0.w, i0.s, i0.c, i0.lam, i0.host, ready=r)


@pytest.mark.parametrize("kind,params", [("MCT", {}), ("MinMin", {}), ("MaxMin", {}), ("RR", {}),
                                          ("GA", {}), ("GWO-REF", {}), ("NSGA-II", {}),
                                          ("HeurLS", {"ls_chunk": 100, "kick": 3}),
                                          ("DR-Greedy", V2), ("DR-PSO", V2), ("DR-BRKGA", V2),
                                          ("DR-GWO", V2)])
def test_every_method_schedules_a_batch_behind_backlogs(kind, params):
    """With VM ready times the makespan can never fall below the largest backlog, the
    budget is respected and the reported fitness is the fitness of the reported schedule."""
    inst = _backlog_inst()
    prob = Problem(inst, DEFAULT_WEIGHTS, "spt", budget=300)
    algorithms.make(kind, params).run(prob, np.random.default_rng(3))
    f, met = prob.best_metrics()
    assert prob.used <= 300
    assert f == pytest.approx(prob.best_f, rel=1e-12)
    assert met[0] >= inst.ready.max() - 1e-9
    assert met[0] >= inst.bounds[0] * (1 - 1e-12)
    f2, met2 = py_eval(inst, prob.best_a, prob.best_order, W, ready=inst.ready)
    assert f == pytest.approx(f2, rel=1e-12)


def test_local_search_uses_its_budget_when_the_bottleneck_holds_no_task():
    """A VM whose backlog exceeds every achievable finish time is the bottleneck but holds
    no task of the batch; the search must then start from a VM that holds one."""
    inst = _backlog_inst()
    prob = Problem(inst, DEFAULT_WEIGHTS, "spt", budget=200)
    a0 = np.zeros(inst.n, dtype=np.int32)              # everything on VM 0
    f0 = prob.evaluate(a0[None, :])[0]
    a, f = prob.local_search(a0, f0, 150, seed=1, p_bott=1.0, p_swap=0.0)
    assert prob.used == 151
    assert f < f0


@pytest.mark.parametrize("kind", ["DR-PSO", "DR-BRKGA", "DR-GWO"])
def test_direct_encoding_ablation_runs_within_budget(kind):
    inst = _inst(40)
    prob = Problem(inst, DEFAULT_WEIGHTS, "spt", budget=400)
    algorithms.make(kind, dict(V2, encoding="direct")).run(prob, np.random.default_rng(0))
    assert prob.used == 400 and np.isfinite(prob.best_f)


def test_stream_is_reproducible_and_work_conserving():
    from ralb.online import make_stream, run_stream
    spec = {"cluster": "table2", "dist": "lognormal", "load": 0.7, "batch": 12, "batches": 5,
            "seed": 4242}
    st = make_stream("S", spec)
    assert st["w"].size == 60 and np.all(np.diff(st["arr"]) >= 0)
    assert st["w"].sum() / (st["s"].sum() * st["period"] * st["batches"]) == pytest.approx(0.7)
    algo = {"label": "DR-PSO", "kind": "DR-PSO", "params": V2}
    r1 = run_stream(st, algo, 11, 0, budget=200)
    r2 = run_stream(make_stream("S", spec), algo, 11, 0, budget=200)
    for k in ("resp_mean", "cost_ratio", "fexp_ratio", "F_batch", "finish"):
        assert r1[k] == r2[k]
    # no task completes before it arrives plus its processing time on the fastest VM,
    # and both linear criteria stay above their lower bounds
    assert r1["resp_mean"] > 0 and r1["cost_ratio"] >= 1 - 1e-12 and r1["fexp_ratio"] >= 1 - 1e-12
    r3 = run_stream(st, {"label": "MCT", "kind": "MCT", "sequencing": "spt"}, 11, 0)
    assert r3["batches"] == r1["batches"] and r3["fe_used"] == r3["batches"]
