"""Select each method's configuration from the development runs.

The rule was fixed before stage D5 (see
configs/algorithms_final.yaml): for each method, keep the configuration with the lowest
mean relative gap of its per-instance mean fitness to the best-known development fitness.
The best-known fitness of an instance is the lowest fitness of any run in stages D2-D5.
DR-GWO's configurations are those of stage D3; every other method's are those of D5.

The script writes results/dev/D5_selected.json (methods ordered by gap) and checks that
each selected configuration is the one frozen in configs/algorithms_final.yaml.  It exits
with status 1 if one is not.

    python scripts/select_configs.py
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tune_dev import expand  # noqa: E402  (the function that built the D5 labels)

STAGES = ("D2_defaults_v2", "D3_drgwo_grid", "D4_bestknown_50k", "D5_tuning")
FINAL_LABEL = {"RKGA": "DR-BRKGA", "RKPSO": "DR-PSO"}   # names used after D5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=str(ROOT / "results" / "dev"))
    ap.add_argument("--grids", default=str(ROOT / "configs" / "tuning_grids.yaml"))
    ap.add_argument("--frozen", default=str(ROOT / "configs" / "algorithms_final.yaml"))
    ap.add_argument("--out", default=None, help="default: <dev>/D5_selected.json")
    args = ap.parse_args()
    dev = Path(args.dev)

    runs = {s: pd.read_csv(dev / s / "runs.csv") for s in STAGES}
    best = pd.concat(runs.values()).groupby("instance").fitness.min()

    def gaps(df):
        m = df.groupby(["kind", "label", "instance"]).fitness.mean()
        rel = m / best.reindex(m.index.get_level_values("instance")).to_numpy() - 1
        return (rel.groupby(level=["kind", "label"]).mean() * 100).rename("gap").reset_index()

    g5 = gaps(runs["D5_tuning"])
    g3 = gaps(runs["D3_drgwo_grid"])
    g3 = g3[g3.kind == "DR-GWO"].assign(label=lambda d: "DR-GWO|" + d.label)
    g = pd.concat([g5, g3], ignore_index=True)
    sel = g.loc[g.groupby("kind").gap.idxmin()].sort_values("gap")

    # parameters of every configuration, as the tuning stages ran them
    grids = yaml.safe_load(Path(args.grids).read_text())
    params = {a["label"]: a["params"] for m in grids for a in expand(m, grids[m])}
    d3_algos = json.loads((dev / "D3_drgwo_grid" / "meta.json").read_text())["algos"]
    if isinstance(d3_algos, str):                 # older records kept the list as text
        d3_algos = ast.literal_eval(d3_algos)
    for a in d3_algos:
        params["DR-GWO|" + a["label"]] = a["params"]
    frozen = {a["label"]: a.get("params", {})
              for a in yaml.safe_load(Path(args.frozen).read_text())["algorithms"]}

    ok = True
    print(f"{'method':8} {'gap %':>7}  frozen  selected configuration")
    for r in sel.itertuples():
        final = FINAL_LABEL.get(r.kind, r.kind)
        if final in frozen:
            match = frozen[final] == params[r.label]
            ok &= match
            flag = "same" if match else "DIFFERS"
        else:
            flag = "not run"          # ILS was dropped after D5 (EXPERIMENT_LOG.md)
        print(f"{r.kind:8} {r.gap:7.3f}  {flag:7} {r.label}")

    out = Path(args.out) if args.out else dev / "D5_selected.json"
    out.write_text(json.dumps(dict(zip(sel.kind, sel.label)), indent=1))
    print(f"-> {out}")
    if not ok:
        print("a selected configuration differs from configs/algorithms_final.yaml", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
