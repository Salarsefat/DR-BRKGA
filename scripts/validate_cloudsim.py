#!/usr/bin/env python3
"""Replay final test schedules in CloudSim Plus 8.0.0 and compare with the analytic
evaluator used during optimisation.

    python scripts/validate_cloudsim.py                       # main_T1, main_T2, main_T3
    python scripts/validate_cloudsim.py --experiments main_T1

Four replays are made: native time units and time scalings by 10^3, 10^4 and 10^6
(cloudlet lengths x k, reported times / k).  What they show (results/validation/
cloudsim_summary.csv):

* native units: CloudSim Plus registers every completion 0.01 s late, a lag that
  accumulates along a VM's queue, and on three trace schedules it registers a completion
  only at the next event of another VM;
* 10^4: no artefact; all schedules agree with the analytic evaluator (the manuscript
  quotes this scale, --reference);
* 10^3: the late-registration artefact appears on 30 schedules of T1 and T2;
* 10^6: exact on T1 and T2, but CloudSim Plus counts instructions in a signed 64-bit
  integer, which overflows for cloudlets longer than 2^63 / 10^6 / k MI: twelve trace
  instances of T3 (those schedules are excluded from the comparison at that scale).

The analytic value of a schedule does not depend on the time unit, so deviations that
come and go with the unit belong to the simulator's event resolution.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb.cloudsim import run_replay, write_replay_file  # noqa: E402
from ralb.instance import Instance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "test"))
    ap.add_argument("--experiments", nargs="+", default=["main_T1", "main_T2", "main_T3"])
    ap.add_argument("--instances", default=str(ROOT / "results" / "instances"))
    ap.add_argument("--out", default=str(ROOT / "results" / "validation"))
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 1000, 10000, 1000000])
    ap.add_argument("--reference", type=int, default=10000,
                    help="time scale whose agreement the manuscript quotes")
    ap.add_argument("--reuse", action="store_true",
                    help="read replay_scale<k>.csv files that exist instead of replaying")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # cloudsim_comparison.csv keeps every replayed schedule; the summary and the values for
    # the manuscript leave out the methods listed in configs/report_v2.yaml
    exclude = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
                  .get("exclude") or [])
    parts, As, Os = [], [], []
    for ex in args.experiments:
        runs = Path(args.runs) / ex
        d = pd.read_csv(runs / "runs.csv")
        a, o = np.load(runs / "assign.npy"), np.load(runs / "order.npy")
        parts.append(d)
        As.append(a)
        Os.append(o)
    width = max(x.shape[1] for x in As)
    pad = lambda x: np.pad(x, ((0, 0), (0, width - x.shape[1])), constant_values=-1)  # noqa: E731
    df = pd.concat(parts, ignore_index=True)
    A = np.vstack([pad(x) for x in As])
    O = np.vstack([pad(x) for x in Os])
    df["sid"] = [f"s{k}" for k in range(len(df))]
    items = []
    for name, g in df.groupby("instance", sort=False):
        inst = Instance.load(Path(args.instances) / "test" / f"{name}.json")
        sch = [(r.sid, A[k, :inst.n], O[k, :inst.n]) for k, r in zip(g.index, g.itertuples())]
        items.append((inst, sch))
    inp = out / "replay_input.txt"
    write_replay_file(inp, items)
    res = {}
    for sc in args.scales:
        t0 = time.time()
        f = out / f"replay_scale{sc}.csv"
        if args.reuse and f.exists():
            cs = pd.read_csv(f, dtype={"id": str})
            print(f"scale {sc}: {len(cs)} schedules read from {f.name}", flush=True)
        else:
            cs = run_replay(inp, f, scale=sc)
            print(f"scale {sc}: {len(cs)} schedules replayed in {time.time() - t0:.0f}s", flush=True)
        res[sc] = cs.set_index("id")
    comp = df[["sid", "instance", "label", "run", "n", "makespan", "rt"]].copy()
    comp["set"] = comp.instance.str[:2]
    # CloudSim Plus counts instructions (MI x 10^6) in a signed 64-bit integer, so with a
    # time scale k a cloudlet overflows when its original length exceeds 2^63 / 10^6 / k MI
    wmax = {inst.name: float(inst.w.max()) for inst, _ in items}
    comp["wmax"] = comp.instance.map(wmax)
    rows = []
    for sc, cs in res.items():
        comp[f"ms_cs_{sc}"] = cs.loc[comp.sid, "makespan"].values
        comp[f"rt_cs_{sc}"] = cs.loc[comp.sid, "mean_rt"].values
        comp[f"done_{sc}"] = cs.loc[comp.sid, "n_finished"].values
        comp[f"overflow_{sc}"] = comp.wmax * sc > (2**63 - 1) / 1e6
        rep = comp[~comp.label.isin(exclude)]        # reported methods only
        for key, sub in [("all", rep)] + list(rep.groupby("set")):
            ok = sub[~sub[f"overflow_{sc}"]]
            dms = ok[f"ms_cs_{sc}"] - ok.makespan
            drt = ok[f"rt_cs_{sc}"] - ok.rt
            rel_ms = 100 * dms / ok.makespan
            a = ok.groupby(["instance", "label"]).makespan.mean().unstack()
            b = ok.groupby(["instance", "label"])[f"ms_cs_{sc}"].mean().unstack()
            taus = [stats.kendalltau(a.loc[i], b.loc[i]).statistic for i in a.index]
            rows.append({"scale": sc, "set": key, "schedules": len(sub),
                         "overflow_instances": int(sub[sub[f"overflow_{sc}"]].instance.nunique()),
                         "overflow_schedules": int(sub[f"overflow_{sc}"].sum()),
                         "compared": len(ok),
                         "unfinished_schedules": int((ok[f"done_{sc}"] != ok.n).sum()),
                         "max_abs_dms_s": float(dms.abs().max()) if len(ok) else np.nan,
                         "max_abs_drt_s": float(drt.abs().max()) if len(ok) else np.nan,
                         "median_rel_dms_pct": float(rel_ms.abs().median()) if len(ok) else np.nan,
                         "max_rel_dms_pct": float(rel_ms.abs().max()) if len(ok) else np.nan,
                         "n_rel_above_half_pct": int((rel_ms.abs() > 0.5).sum()),
                         "n_rel_above_2_pct": int((rel_ms.abs() > 2.0).sum()),
                         "n_late_or_unfinished": int(((rel_ms.abs() > 0.5)
                                                      | (ok[f"done_{sc}"] != ok.n)).sum()),
                         "kendall_tau_ms_min": float(np.nanmin(taus)) if len(ok) else np.nan,
                         "kendall_tau_ms_mean": float(np.nanmean(taus)) if len(ok) else np.nan})
    comp.to_csv(out / "cloudsim_comparison.csv", index=False)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "cloudsim_summary.csv", index=False)
    print(summ.to_string(index=False))
    v = summ.set_index(["scale", "set"])

    def sci(x):
        e = int(np.floor(np.log10(abs(x))))
        return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"

    def word(k):
        return ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "ten", "eleven", "twelve"][k] if 0 <= k <= 12 else str(k)

    nat = v.loc[1]
    vals = {"cs.n": f"{int(nat.loc['all', 'schedules']):,}",
            "cs.inst": str(df.instance.nunique()),
            "cs.finished": "all" if int(nat.loc["all", "unfinished_schedules"]) == 0 else "NOT ALL",
            "cs.medrel": f"{nat.loc['all', 'median_rel_dms_pct']:.2f}",
            "cs.maxrel.S": f"{max(nat.loc['T1', 'max_rel_dms_pct'], nat.loc['T2', 'max_rel_dms_pct']):.1f}",
            "cs.maxabs.S": f"{max(nat.loc['T1', 'max_abs_dms_s'], nat.loc['T2', 'max_abs_dms_s']):.2f}",
            "cs.maxrel": f"{nat.loc['all', 'max_rel_dms_pct']:.1f}",
            "cs.maxrel.T3": f"{nat.loc['T3', 'max_rel_dms_pct']:.1f}",
            "cs.nbig.T3": word(int(nat.loc["T3", "n_rel_above_2_pct"])),
            "cs.nbig.S": word(int(nat.loc["T1", "n_rel_above_2_pct"] + nat.loc["T2", "n_rel_above_2_pct"])),
            "cs.n.T3": f"{int(nat.loc['T3', 'schedules']):,}",
            "cs.taumin": f"{nat.loc['all', 'kendall_tau_ms_min']:.2f}",
            "cs.taumean": f"{nat.loc['all', 'kendall_tau_ms_mean']:.3f}"}
    ref = args.reference
    if ref in res:
        r = v.loc[ref]
        e = int(round(np.log10(ref)))
        vals["cs.ref.scale"] = f"$10^{{{e}}}$"
        vals["cs.ref.finished"] = "all" if int(r.loc["all", "unfinished_schedules"]) == 0 else "NOT ALL"
        vals["cs.ref.overflow"] = str(int(r.loc["all", "overflow_schedules"]))
        vals["cs.ref.maxabs"] = sci(r.loc["all", "max_abs_dms_s"])
        vals["cs.ref.maxabsrt"] = sci(r.loc["all", "max_abs_drt_s"])
        vals["cs.ref.maxrel"] = sci(r.loc["all", "max_rel_dms_pct"])
        vals["cs.ref.taumin"] = f"{r.loc['all', 'kendall_tau_ms_min']:.2f}"
    if 1000 in res:
        r = v.loc[1000]
        vals["cs.k3.nbig"] = str(int(r.loc["all", "n_rel_above_half_pct"]))
        vals["cs.k3.affected"] = str(int(r.loc["all", "n_late_or_unfinished"]))
        vals["cs.k3.unfinished.word"] = word(int(r.loc["all", "unfinished_schedules"]))
        vals["cs.k3.unfinished"] = str(int(r.loc["all", "unfinished_schedules"]))
        vals["cs.k3.maxrel"] = f"{r.loc['all', 'max_rel_dms_pct']:.1f}"
    if 1000000 in res:
        r = v.loc[1000000]
        vals["cs.k6.overflow.inst"] = word(int(r.loc["all", "overflow_instances"]))
        vals["cs.k6.overflow.sched"] = f"{int(r.loc['all', 'overflow_schedules']):,}"
        vals["cs.k6.maxabs"] = sci(r.loc["all", "max_abs_dms_s"])
        vals["cs.k6.limit"] = f"{(2**63 - 1) / 1e12 / 1e6:.1f}"         # million MI
    stats_dir = ROOT / "results" / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "cloudsim_values.json").write_text(json.dumps(vals, indent=1))

if __name__ == "__main__":
    main()
