"""ctypes bindings to the compiled core (``_core.c``).

The shared library is compiled on first use with the system C compiler
(``gcc`` by default, override with the ``CC`` environment variable). Set
``RALB_LIB_DIR`` to build it outside the package directory.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

NMET = 8
MET_NAMES = ("makespan", "rt", "cost", "fexp", "util", "di", "busy", "rel")

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "_core.c"
_EXT = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
_LIB = None

_d = ctypes.c_double
_i = ctypes.c_int
_u64 = ctypes.c_uint64
_pd = ctypes.POINTER(ctypes.c_double)
_pi = ctypes.POINTER(ctypes.c_int)


def lib_path() -> Path:
    base = Path(os.environ.get("RALB_LIB_DIR", _HERE))
    return base / f"_ralbcore{_EXT}"


def build(force: bool = False) -> Path:
    """Compile ``_core.c`` into a shared library (only if missing or stale)."""
    out = lib_path()
    if out.exists() and not force and out.stat().st_mtime >= _SRC.stat().st_mtime:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cc = os.environ.get("CC", "gcc")
    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    cmd = [cc, "-O3", "-std=c11", "-fPIC", "-shared", str(_SRC), "-o", str(tmp), "-lm"]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)  # atomic: safe when several processes build at once
    return out


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(build()))
        L.ralb_eval.restype = _d
        L.ralb_eval.argtypes = [_i, _i, _pd, _pd, _pd, _pd, _pi, _pi, _pd, _pd, _pd, _pd]
        L.ralb_eval_pop.restype = None
        L.ralb_eval_pop.argtypes = [_i, _i, _i, _pd, _pd, _pd, _pd, _pi, _pi, _pd, _pd, _pd, _pd,
                                    _pd]
        L.ralb_decode.restype = None
        L.ralb_decode.argtypes = [_i, _i, _i, _pd, _pd, _pd, _pd, _pd, _pd, _pd, _pd, _i,
                                  _d, _d, _d, _i, _i, _pi, _pd, _d, _d]
        L.ralb_local_search.restype = _i
        L.ralb_local_search.argtypes = [_i, _i, _pd, _pd, _pd, _pd, _pi, _pi, _pd, _pd, _pd,
                                        _i, _u64, _d, _d, _d, _pd, _pd]
        L.ralb_ref_decode.restype = None
        L.ralb_ref_decode.argtypes = [_i, _i, _i, _pd, _pd, _pd, _pd, _d, _d, _d, _d, _d,
                                      _u64, _pi, _pd]
        L.ralb_fault_sim.restype = None
        L.ralb_fault_sim.argtypes = [_i, _i, _pd, _pd, _pd, _pi, _pi, _i, _d, _u64, _pd]
        _LIB = L
    return _LIB


def _dp(a: np.ndarray):
    return a.ctypes.data_as(_pd)


def _ip(a: np.ndarray):
    return a.ctypes.data_as(_pi)


def f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def i32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int32)


FITNESS_VERSIONS = {"v2": 0.0, "v1": 1.0}


class CoreInstance:
    """Holds contiguous copies of an instance's arrays plus cached ctypes pointers.

    ``weights`` are the five objective weights (makespan, response time, cost, failure
    exposure, utilisation); ``fitness`` selects the scalarisation ("v2" log-ratios, the
    default, or "v1" linear ratios); ``scale`` normalises the decoder's marginal scores
    (makespan, response time, cost, failure exposure and, for decoder mode 3, total busy
    time) and defaults to the bounds; ``ready`` holds the VM ready times of a batch that
    starts behind committed work (``None`` = all VMs idle, the static setting).
    """

    def __init__(self, w, s, c, lam, bounds, weights, fitness="v2", scale=None, ready=None):
        self.w, self.s, self.c, self.lam = f64(w), f64(s), f64(c), f64(lam)
        self.bnd = f64(bounds)
        wt = list(np.asarray(weights, dtype=np.float64).ravel()[:5])
        self.wt = f64(wt + [FITNESS_VERSIONS[fitness]])
        self.fitness = fitness
        self.n, self.m = int(self.w.size), int(self.s.size)
        self.pw, self.ps, self.pc, self.pl = _dp(self.w), _dp(self.s), _dp(self.c), _dp(self.lam)
        self.pb, self.pwt = _dp(self.bnd), _dp(self.wt)
        if ready is not None and np.any(np.asarray(ready) != 0.0):
            self.rdy = f64(ready)
            if self.rdy.size != self.m:
                raise ValueError("ready must hold one value per VM")
            self.prdy = _dp(self.rdy)
        else:                                   # NULL: the arithmetic of version 1
            self.rdy = None
            self.prdy = ctypes.cast(None, _pd)
        self.set_scale(self.bnd[:4] if scale is None else scale)
        self.L = lib()

    def set_scale(self, scale):
        sc = np.asarray(scale, dtype=np.float64).ravel()
        if sc.size < 5:                         # busy-time scale: only decoder mode 3 reads it
            sc = np.concatenate([sc[:4], [float(self.w.sum() / self.s.mean())]])
        self.scl = f64(sc[:5])
        self.pscl = _dp(self.scl)

    # -- evaluation -------------------------------------------------------
    def eval_one(self, assign, order):
        a, o = i32(assign), i32(order)
        met = np.empty(NMET)
        f = self.L.ralb_eval(self.n, self.m, self.pw, self.ps, self.pc, self.pl,
                             _ip(o), _ip(a), self.pb, self.pwt, _dp(met), self.prdy)
        return float(f), met

    def eval_pop(self, assigns, order, with_metrics: bool = False):
        A, o = i32(assigns), i32(order)
        P = A.shape[0]
        fit = np.empty(P)
        mets = np.empty((P, NMET)) if with_metrics else None
        self.L.ralb_eval_pop(P, self.n, self.m, self.pw, self.ps, self.pc, self.pl, _ip(o),
                             _ip(A), self.pb, self.pwt, _dp(fit),
                             _dp(mets) if with_metrics else ctypes.cast(None, _pd), self.prdy)
        return (fit, mets) if with_metrics else fit

    # -- proposed decoder -----------------------------------------------
    def decode(self, X, tau, th_lo, th_hi, guard, mode, g_off=2.0, mu_range=4.0):
        """Decode key vectors.  ``g_off`` < 1 makes the threshold gene switch the load
        guard off above ``g_off`` and spreads [th_lo, th_hi] over the genes below it.
        Mode 4 reads five further keys (trade-off coefficients, see ``_core.c``), so its
        vectors have length 2n+6; ``mu_range`` bounds the coefficient multipliers."""
        X = f64(X)
        P, dim = X.shape
        if dim != 2 * self.n + (6 if int(mode) == 4 else 1):
            raise ValueError("key vectors must have length 2n+1 (2n+6 for decoder mode 4)")
        out = np.empty((P, self.n), dtype=np.int32)
        self.L.ralb_decode(P, self.n, self.m, self.pw, self.ps, self.pc, self.pl, self.pb,
                           self.pscl, self.pwt, _dp(X), dim, float(tau), float(th_lo), float(th_hi),
                           int(bool(guard)), int(mode), _ip(out), self.prdy, float(g_off),
                           float(mu_range))
        return out

    # -- local search ----------------------------------------------------
    def local_search(self, assign, order, fit, budget, seed, p_bott=0.5, p_swap=0.3, p_guide=0.0):
        a = i32(assign).copy()
        o = i32(order)
        f = np.array([fit], dtype=np.float64)
        trace = np.empty(max(int(budget), 1))
        used = self.L.ralb_local_search(self.n, self.m, self.pw, self.ps, self.pc, self.pl,
                                        _ip(o), _ip(a), self.pb, self.pwt, _dp(f), int(budget),
                                        int(seed) & 0xFFFFFFFFFFFFFFFF, float(p_bott),
                                        float(p_swap), float(p_guide), _dp(trace), self.prdy)
        return a, float(f[0]), int(used), trace[:used].copy()

    # -- rebuilt reference repair --------------------------------------
    def ref_decode(self, X, seed, alpha=1.0, beta=1.0, gamma=1.0, maxtt_factor=0.0):
        X = f64(X)
        P = X.shape[0]
        out = np.empty((P, self.n), dtype=np.int32)
        self.L.ralb_ref_decode(P, self.n, self.m, self.pw, self.ps, self.pl, _dp(X),
                               float(alpha), float(beta), float(gamma), float(maxtt_factor),
                               float(self.s.mean()), int(seed) & 0xFFFFFFFFFFFFFFFF, _ip(out),
                               self.prdy)
        return out

    # -- fault injection ---------------------------------------------------
    def fault_sim(self, assign, order, reps, repair, seed):
        a, o = i32(assign), i32(order)
        out = np.empty((int(reps), 3))
        self.L.ralb_fault_sim(self.n, self.m, self.pw, self.ps, self.pl, _ip(o), _ip(a),
                              int(reps), float(repair), int(seed) & 0xFFFFFFFFFFFFFFFF, _dp(out))
        return out
