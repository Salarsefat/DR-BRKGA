#!/usr/bin/env python3
"""Export the development-stage numbers that the manuscript quotes
(results/dev3/<stage>/selected.json and summary.csv) to results/stats/design_values.json."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "results" / "dev3"
# methods of the frozen campaign that the manuscript does not report (configs/report_v2.yaml)
EXCLUDE = set((yaml.safe_load((ROOT / "configs" / "report_v2.yaml").read_text()) or {})
              .get("exclude") or [])


def main():
    V = {}
    n_cfg = 0
    for st in ("E3", "E4", "E5", "E6"):
        sel = json.loads((DEV / st / "selected.json").read_text())
        for k, v in sel.items():
            if k in EXCLUDE:
                continue
            if st == "E3":
                V["dev.E3.grid"] = str(v["grid_size"])
                n_cfg += v["grid_size"]
                continue
            V[f"dev.gap.{k}"] = f"{v['gap_pct']:.2f}"
            V[f"dev.gap1.{k}"] = f"{v['gap_pct']:.1f}"
            V[f"dev.grid.{k}"] = str(v["grid_size"])
            n_cfg += v["grid_size"]
    V["dev.configs"] = str(n_cfg)
    V["legacy.n"] = str(len(list((ROOT / "legacy_v1" / "results" / "instances" / "test").glob("*.json"))))
    g4 = pd.read_csv(DEV / "E4" / "gaps_to_best_known.csv", index_col=0)
    sel4 = json.loads((DEV / "E4" / "selected.json").read_text())
    for k, v in sel4.items():
        for w in ("equal", "w_ms", "w_rt", "w_cost", "w_fe", "w_util"):
            V[f"dev.gapw.{w}.{k}"] = f"{g4.loc[v['label'], w]:.2f}"
    # stages E1 and E2: mean fitness of version 1 and of the trade-off genes under the
    # reliability-heavy weights
    e1 = pd.read_csv(DEV / "E1" / "summary.csv").set_index(["label", "weights"]).mean_F
    e2 = pd.read_csv(DEV / "E2" / "summary.csv").set_index(["label", "weights"]).mean_F
    V["dev.E1.v1.w_fe"] = f"{e1[('A0 v1 frozen', 'w_fe')]:.3f}"
    V["dev.E1.ga.w_fe"] = f"{e1[('GA+SPT', 'w_fe')]:.3f}"
    V["dev.E2.genes.w_fe"] = f"{e2[('B4 genes+relin2 M8', 'w_fe')]:.3f}"
    V["dev.E2.genes.gain"] = f"{100 * (1 - e2[('B4 genes+relin2 M8', 'w_fe')] / e1[('A0 v1 frozen', 'w_fe')]):.0f}"
    out = ROOT / "results" / "stats"
    out.mkdir(parents=True, exist_ok=True)
    (out / "design_values.json").write_text(json.dumps(V, indent=1))
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
