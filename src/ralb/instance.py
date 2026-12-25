"""Problem instances: heterogeneous VMs (one PE each) and independent cloudlets.

The default data centre reproduces Table 2 of Sefati et al. (J. Supercomput. 78:18-42):
three hosts with 4 x 5000, 2 x 2500 and 1 x 1000 MIPS processing elements.  The paper
does not report the number of VMs; we create one VM per PE (7 VMs).

All quantities that the paper leaves unreported (task lengths, prices, failure rates)
are generated here from explicit, documented distributions.  Generated instances are
written to JSON so that experiments never depend on random-stream stability across
library versions.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Table 2 of the reference paper (per-PE MIPS; RAM/storage/bandwidth kept for CloudSim)
TABLE2_HOSTS = (
    {"pes": 4, "mips": 5000.0, "ram_mb": 204800, "storage_mb": 1048576, "bw_mbps": 102400},
    {"pes": 2, "mips": 2500.0, "ram_mb": 102400, "storage_mb": 1048576, "bw_mbps": 102400},
    {"pes": 1, "mips": 1000.0, "ram_mb": 51200, "storage_mb": 1048576, "bw_mbps": 102400},
)

# Pricing: affine in MIPS, per hour; converted to $/s.  (Assumption; see README.)
PRICE_BASE_PER_H = 0.02
PRICE_PER_KMIPS_PER_H = 0.05
# VM failure rates (1/s), log-uniform.  (Assumption; see README.)  Trace workloads have
# tasks ~100x longer than the synthetic ones, so their rates are divided by 100 to keep the
# expected number of failures per batch of the same order (~0.01-0.1).
LAMBDA_LO, LAMBDA_HI = 1e-4, 2e-3
TRACE_LAMBDA_DIVISOR = 100.0


# --------------------------------------------------------------------- bounds
def makespan_lb(w: np.ndarray, s: np.ndarray, ready: np.ndarray | None = None) -> float:
    """Lower bound for Q||Cmax: max(sum w / sum s, max_k W_k / S_k) over the k largest
    tasks and k fastest machines.  With VM ready times r_j the first term becomes the
    water level z that solves sum_j s_j max(0, z - r_j) = sum w, and the bound is at
    least max_j r_j, since committed work counts towards the makespan of the batch."""
    wd = np.sort(w)[::-1]
    sd = np.sort(s)[::-1]
    k = min(wd.size, sd.size)
    lb = w.sum() / s.sum()
    ratios = np.cumsum(wd[:k]) / np.cumsum(sd[:k])
    out = float(max(lb, ratios.max()))
    if ready is not None and np.any(ready > 0):
        out = max(out, water_level(float(w.sum()), s, ready), float(ready.max()))
    return out


def water_level(work: float, s: np.ndarray, ready: np.ndarray) -> float:
    """Smallest z with sum_j s_j max(0, z - r_j) >= work (divisible work, VMs free at r_j)."""
    o = np.argsort(ready, kind="stable")
    r, sp = ready[o], s[o]
    cap, speed = 0.0, 0.0
    for k in range(r.size):
        speed += sp[k]
        nxt = r[k + 1] if k + 1 < r.size else np.inf
        if cap + speed * (nxt - r[k]) >= work:
            return float(r[k] + (work - cap) / speed)
        cap += speed * (nxt - r[k])
    return float("inf")


def rt_opt(w: np.ndarray, s: np.ndarray) -> float:
    """Exact minimum mean flow time for Q||sum C_j (all releases at 0):
    pick the n smallest positional coefficients k/s_j and match them with the tasks in
    non-increasing length order (Horowitz & Sahni, 1976)."""
    n = w.size
    coefs = (np.arange(1, n + 1, dtype=np.float64)[:, None] / s[None, :]).ravel()
    best = np.partition(coefs, n - 1)[:n]
    best.sort()
    wd = np.sort(w)[::-1]
    return float((wd * best).sum() / n)


def cost_lb(w, s, c) -> float:
    return float(w.sum() * np.min(c / s))


def fexp_lb(w, s, lam) -> float:
    return float(w.sum() * np.min(lam / s))


# ------------------------------------------------------------------ instance
@dataclass
class Instance:
    name: str
    w: np.ndarray          # task lengths (MI)
    s: np.ndarray          # VM speeds (MIPS)
    c: np.ndarray          # VM prices ($/s)
    lam: np.ndarray        # VM failure rates (1/s)
    host: np.ndarray       # host index of each VM
    meta: dict = field(default_factory=dict)
    ready: np.ndarray | None = None   # VM ready times (s); None = static batch, all idle

    def __post_init__(self):
        self.w = np.asarray(self.w, dtype=np.float64)
        self.s = np.asarray(self.s, dtype=np.float64)
        self.c = np.asarray(self.c, dtype=np.float64)
        self.lam = np.asarray(self.lam, dtype=np.float64)
        self.host = np.asarray(self.host, dtype=np.int64)
        self.n, self.m = int(self.w.size), int(self.s.size)
        self.fcfs = np.arange(self.n, dtype=np.int32)
        self.spt = np.argsort(self.w, kind="stable").astype(np.int32)
        if self.ready is not None:
            self.ready = np.asarray(self.ready, dtype=np.float64)
            if not np.any(self.ready > 0):
                self.ready = None
        # response time: the ready-time-free optimum stays a valid lower bound
        self.bounds = np.array([
            makespan_lb(self.w, self.s, self.ready),
            rt_opt(self.w, self.s),
            cost_lb(self.w, self.s, self.c),
            fexp_lb(self.w, self.s, self.lam),
            1.0,
        ])

    def to_json(self) -> dict:
        d = {"name": self.name, "w": self.w.tolist(), "s": self.s.tolist(),
             "c": self.c.tolist(), "lam": self.lam.tolist(), "host": self.host.tolist(),
             "meta": self.meta}
        if self.ready is not None:
            d["ready"] = self.ready.tolist()
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Instance":
        return cls(d["name"], d["w"], d["s"], d["c"], d["lam"], d["host"], d.get("meta", {}),
                   d.get("ready"))

    def save(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: Path) -> "Instance":
        return cls.from_json(json.loads(Path(path).read_text()))


# ------------------------------------------------------------------ clusters
def cluster_from_hosts(host_types, counts=None):
    """One VM per processing element. Returns (speeds, host index, host-type index)."""
    counts = counts or [1] * len(host_types)
    s, host, htype = [], [], []
    h = 0
    for t, (ht, cnt) in enumerate(zip(host_types, counts)):
        for _ in range(cnt):
            for _ in range(ht["pes"]):
                s.append(ht["mips"])
                host.append(h)
                htype.append(t)
            h += 1
    return np.array(s), np.array(host), np.array(htype)


def table2_cluster():
    return cluster_from_hosts(TABLE2_HOSTS)


def scaled_cluster(counts=(4, 6, 12)):
    """40 VMs from replicated Table-2 host types: 4x(4x5000) + 6x(2x2500) + 12x(1x1000)."""
    return cluster_from_hosts(TABLE2_HOSTS, list(counts))


def prices(s: np.ndarray, base=PRICE_BASE_PER_H, per_k=PRICE_PER_KMIPS_PER_H) -> np.ndarray:
    return (base + per_k * s / 1000.0) / 3600.0


def failure_rates(m: int, rng: np.random.Generator, lo=LAMBDA_LO, hi=LAMBDA_HI) -> np.ndarray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), m))


# --------------------------------------------------------------------- tasks
def tasks_uniform(n, rng, lo=1000.0, hi=20000.0):
    return rng.uniform(lo, hi, n)


def tasks_lognormal(n, rng, median=6000.0, sigma=1.0, lo=500.0, hi=200000.0):
    w = np.exp(rng.normal(np.log(median), sigma, n))
    return np.clip(w, lo, hi)


def load_swf_runtimes(path: Path) -> np.ndarray:
    """Read a Standard Workload Format log and return the run times (s) of jobs with
    positive run time and processor count, in submission order (status 1 or unknown)."""
    op = gzip.open if str(path).endswith(".gz") else open
    vals = []
    with op(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            f = line.split()
            if len(f) < 11:
                continue
            run_time, procs, status = float(f[3]), float(f[4]), int(float(f[10]))
            if run_time <= 0 or procs <= 0 or status not in (1, -1):
                continue
            vals.append(run_time)
    return np.array(vals)


def tasks_from_trace(runtimes: np.ndarray, start: int, n: int, mips_ref=1000.0):
    """n consecutive jobs from `start`; each job becomes a sequential cloudlet whose length
    is its recorded run time on a 1000-MIPS reference core."""
    if start + n > runtimes.size:
        raise ValueError("trace window out of range")
    return runtimes[start:start + n] * mips_ref


# ------------------------------------------------------------------ factory
def make_instance(name: str, spec: dict, trace_runtimes: np.ndarray | None = None) -> Instance:
    """spec keys: cluster ('table2'|'scaled'), dist ('uniform'|'lognormal'|'trace'),
    n, seed, and for traces: start."""
    rng = np.random.default_rng(int(spec["seed"]))
    if spec["cluster"] == "table2":
        s, host, _ = table2_cluster()
    elif spec["cluster"] == "scaled":
        s, host, _ = scaled_cluster(tuple(spec.get("counts", (4, 6, 12))))
    else:
        raise ValueError(spec["cluster"])
    div = TRACE_LAMBDA_DIVISOR if spec["dist"] == "trace" else 1.0
    lam = failure_rates(s.size, rng, spec.get("lam_lo", LAMBDA_LO / div),
                        spec.get("lam_hi", LAMBDA_HI / div))
    c = prices(s)
    n = int(spec["n"])
    if spec["dist"] == "uniform":
        w = tasks_uniform(n, rng)
    elif spec["dist"] == "lognormal":
        w = tasks_lognormal(n, rng)
    elif spec["dist"] == "trace":
        if trace_runtimes is None:
            raise ValueError("trace instance requested but no trace loaded")
        w = tasks_from_trace(trace_runtimes, int(spec["start"]), n)
    else:
        raise ValueError(spec["dist"])
    w = np.maximum(np.round(w), 1.0)   # CloudSim cloudlet lengths are integer MI
    meta = dict(spec)
    return Instance(name, w, s, c, lam, host, meta)
