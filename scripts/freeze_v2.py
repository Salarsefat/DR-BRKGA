#!/usr/bin/env python3
"""Freeze the version-2 methods before the test suite is generated or run.

    python scripts/freeze_v2.py            # write configs/algorithms_v2.yaml and the record
    python scripts/freeze_v2.py --check    # recompute the digests and compare

The method list is assembled from the selections of the design stages (development data
only): the decoder settings (E3), the three searchers of the decoder framework (E4), the
conventional metaheuristics and the decoder-free local search with shortest-first
sequencing (E5), NSGA-II (E6) and, for the runs in the baselines' original submission
order, the settings selected in version 1 (stage D5, legacy_v1/configs).  The record
experiments/FREEZE_v2.json holds the SHA-256 digests of the three configuration files and
of the method code (C core, evaluator, instance model, runner and algorithms); the test
instances are generated only after it exists.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEV3 = ROOT / "results" / "dev3"
FILES = ["configs/algorithms_v2.yaml", "configs/experiments_v2.yaml", "configs/scenarios.yaml"]
RECORD = ROOT / "experiments" / "FREEZE_v2.json"


def sel(stage):
    return json.loads((DEV3 / stage / "selected.json").read_text())


# the code that defines the methods, how a schedule is evaluated and how the experiments
# apply the methods; the analysis modules (analysis.py, bounds.py, simulate.py,
# cloudsim.py) only read results
METHOD_CODE = ["src/ralb/_core.c", "src/ralb/core.py", "src/ralb/problem.py",
               "src/ralb/instance.py", "src/ralb/runner.py", "src/ralb/online.py",
               "src/ralb/algorithms", "scripts/run_test.py", "scripts/run_online.py",
               "scripts/make_instances.py"]


def src_digest():
    """SHA-256 over the sorted 'digest  path' lines of the method code."""
    files = []
    for item in METHOD_CODE:
        q = ROOT / item
        files += sorted(f for f in q.rglob("*.py")) if q.is_dir() else [q]
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n"
             for f in sorted(files)]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def digests():
    d = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
    d["method code (" + ", ".join(METHOD_CODE) + ")"] = src_digest()
    return d


SEARCHERS = ("DR-BRKGA", "DR-PSO", "DR-GWO")


def build():
    e3, e4, e5, e6 = sel("E3"), sel("E4"), sel("E5"), sel("E6")
    legacy = {a["label"]: a for a in yaml.safe_load(
        (ROOT / "legacy_v1" / "configs" / "algorithms_final.yaml").read_text())["algorithms"]}
    dec = {k: e3["DR-BRKGA"]["params"][k] for k in ("mode", "g_off", "n_seeds", "mu_range", "n_relin")}
    # primary method: the searcher with the lowest development gap in stage E4
    primary = min(SEARCHERS, key=lambda k: e4[k]["gap_pct"])
    par = e4[primary]["params"]
    spt = "spt"
    main = [{"label": h, "kind": h, "sequencing": spt} for h in ("RR", "MCT", "MinMin", "MaxMin")]
    main.append({"label": "DR-Greedy", "kind": "DR-Greedy", "params": dict(dec)})
    for k in ("GA", "PSO", "ABC", "GWO", "GWO-REF"):
        main.append({"label": k, "kind": k, "params": e5[k]["params"], "sequencing": spt})
    main.append({"label": "NSGA-II", "kind": "NSGA-II", "params": e6["NSGA-II"]["params"],
                 "sequencing": spt})
    main.append({"label": "HeurLS", "kind": "HeurLS", "params": e5["HeurLS"]["params"]})
    for k in SEARCHERS:
        main.append({"label": k, "kind": k, "params": e4[k]["params"]})

    native = [{"label": f"{h}/native", "kind": h} for h in ("RR", "MCT", "MinMin", "MaxMin")]
    for k in ("GA", "PSO", "ABC", "GWO", "GWO-REF"):
        native.append({"label": f"{k}/native", "kind": k, "params": legacy[k]["params"]})

    v1 = legacy["DR-BRKGA"]["params"]
    abl = [
        {"label": f"{primary} (full)", "kind": primary, "params": dict(par)},
        {"label": "- local search", "kind": primary, "params": dict(par, ls_frac=0.0)},
        {"label": "- seeding", "kind": primary, "params": dict(par, seeding=False)},
        {"label": "- re-linearised seeds", "kind": primary, "params": dict(par, n_relin=0)},
        {"label": "- trade-off genes", "kind": primary, "params": dict(par, mode=1, n_relin=0)},
        {"label": "- guard-free band", "kind": primary, "params": dict(par, g_off=2.0)},
        {"label": "- load guard", "kind": primary, "params": dict(par, guard=False)},
        {"label": "- RCL choice keys", "kind": primary, "params": dict(par, tau=0.0)},
        {"label": "- QoS score (ECT)", "kind": primary, "params": dict(par, mode=0, n_relin=0)},
        {"label": "- SPT sequencing", "kind": primary,
         "params": dict(par, sequencing="fcfs"), "sequencing": "fcfs"},
        {"label": "- guided search (random keys)", "kind": "DR-GWO",
         "params": dict(dec, use_gwo=False, stall=0, ls_frac=par["ls_frac"])},
        {"label": "- decoder (direct)", "kind": primary, "params": dict(par, encoding="direct")},
        {"label": "version 1 (DR-BRKGA)", "kind": "DR-BRKGA", "params": dict(v1)},
    ]
    doc = {
        "frozen_on": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        + " (before the version-2 test suite was generated)",
        "selection_rule": "Per method, the configuration with the lowest mean relative gap of "
                          "the per-instance mean fitness to the best-known development fitness, "
                          "averaged over the 10 development instances and six weight vectors "
                          "(10 runs, 1,010 evaluations); see scripts/dev_v2.py.  The primary "
                          "method is the searcher of the decoder framework with the lowest such "
                          "gap in stage E4.",
        "primary": primary,
        "development_gap_pct": {k: round(e4[k]["gap_pct"], 4) for k in SEARCHERS},
        "main": main, "native": native, "ablation": abl,
    }
    header = ("# FROZEN version-2 methods (selected on development data only; see\n"
              "# experiments/EXPERIMENT_LOG.md, stages E3-E6, and scripts/freeze_v2.py).\n"
              "# Do not edit after the test phase.  kind = class in ralb.algorithms.REGISTRY;\n"
              "# label = name used in the result files.  main: every method with\n"
              "# shortest-first sequencing; native: the baselines in their original order;\n"
              "# ablation: one component of the primary method removed or replaced at a time.\n")
    (ROOT / "configs" / "algorithms_v2.yaml").write_text(
        header + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=110))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        rec = json.loads(RECORD.read_text())
        now = digests()
        bad = [k for k in rec["sha256"] if rec["sha256"][k] != now.get(k)]
        for k, v in now.items():
            print(f"{'ok  ' if k not in bad else 'DIFF'} {v[:16]}  {k}")
        sys.exit(1 if bad else 0)
    if RECORD.exists():
        sys.exit("experiments/FREEZE_v2.json exists: the methods are already frozen")
    build()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    rec = {"frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "git_head_before_freeze": head.stdout.strip() or None,
           "test_instances_present": (ROOT / "results" / "instances" / "test").exists(),
           "sha256": digests()}
    RECORD.write_text(json.dumps(rec, indent=1))
    for k, v in rec["sha256"].items():
        print(f"{v[:16]}  {k}")
    print(f"-> {RECORD}")


if __name__ == "__main__":
    main()
