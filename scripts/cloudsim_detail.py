#!/usr/bin/env python3
"""Per-cloudlet comparison of one schedule between CloudSim Plus and the analytic model.

    python scripts/cloudsim_detail.py T3_tr_n0050_k06 DR-BRKGA 21            # native units
    python scripts/cloudsim_detail.py T3_tr_n0050_k06 DR-BRKGA 21 --scale 10000
    python scripts/cloudsim_detail.py --outliers       # the native-scale outliers of T3

Prints, for the cloudlets with the largest deviation, the start and finish recorded by
CloudSim Plus, the finish time of the analytic model and their difference, and the lag of
the k-th cloudlet of a queue (least-squares line).  Used to document the event-resolution
artefacts described in experiments/EXPERIMENT_LOG.md.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb.cloudsim import analytic_times, run_replay, write_replay_file  # noqa: E402
from ralb.instance import Instance  # noqa: E402


def detail(instance, label, run, scale, runs_dir):
    exp = f"main_{instance[:2]}"
    d = pd.read_csv(runs_dir / exp / "runs.csv")
    k = d[(d.instance == instance) & (d.label == label) & (d.run == run)].index[0]
    inst = Instance.load(ROOT / "results" / "instances" / "test" / f"{instance}.json")
    a = np.load(runs_dir / exp / "assign.npy")[k, :inst.n]
    o = np.load(runs_dir / exp / "order.npy")[k, :inst.n]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_replay_file(tmp / "in.txt", [(inst, [("s0", a, o)])])
        out = run_replay(tmp / "in.txt", tmp / "out.csv", detail=tmp / "det.csv", k_detail=1,
                         scale=scale)
        det = pd.read_csv(tmp / "det.csv")
    fin = analytic_times(inst, a, o)
    det["analytic"] = fin[det.cloudlet.values]
    det["dev"] = det.finish - det.analytic
    det = det.sort_values(["vm", "start"])
    det["pos"] = det.groupby("vm").cumcount() + 1
    return det, float(out.makespan.iloc[0]), float(fin.max()), int(out.n_finished.iloc[0])


def report(instance, label, run, scale, runs_dir):
    det, ms_cs, ms_an, done = detail(instance, label, run, scale, runs_dir)
    print(f"{instance} {label} run {run}, scale {scale}: makespan CloudSim {ms_cs:.6f} s, "
          f"analytic {ms_an:.6f} s, cloudlets finished {done} of {len(det)}")
    usual = det[det.dev.abs() < 1.0]
    if len(usual) > 2:
        slope, icpt = np.polyfit(usual.pos, usual.dev, 1)
        print(f"  lag of the k-th cloudlet of a queue: {slope:.5f} k {icpt:+.5f} s "
              f"({len(usual)} cloudlets)")
    worst = det.reindex(det.dev.abs().sort_values().index).tail(5)
    print(worst[["cloudlet", "vm", "pos", "start", "finish", "analytic", "dev"]]
          .round(6).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance", nargs="?")
    ap.add_argument("label", nargs="?")
    ap.add_argument("run", nargs="?", type=int)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--outliers", action="store_true")
    ap.add_argument("--runs", default=str(ROOT / "results" / "test"))
    args = ap.parse_args()
    runs_dir = Path(args.runs)
    if args.outliers:
        import yaml
        exclude = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
                      .get("exclude") or [])
        c = pd.read_csv(ROOT / "results" / "validation" / "cloudsim_comparison.csv")
        c = c[~c.label.isin(exclude)]                       # reported methods only
        rel = 100 * (c.ms_cs_1 - c.makespan).abs() / c.makespan
        for r in c[rel > 2].itertuples():
            report(r.instance, r.label, int(r.run), 1, runs_dir)
            report(r.instance, r.label, int(r.run), 10000, runs_dir)
    else:
        report(args.instance, args.label, args.run, args.scale, runs_dir)


if __name__ == "__main__":
    main()
