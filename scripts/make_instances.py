#!/usr/bin/env python3
"""Generate the development and test instances as JSON files.

    python scripts/make_instances.py --trace data/NASA-iPSC-1993-3.1-cln.swf.gz --out results/instances
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb.instance import load_swf_runtimes, make_instance  # noqa: E402


def test_specs(cfg: dict):
    specs = []
    for set_name, t in cfg["test"].items():
        for ni, n in enumerate(t["ns"]):
            for k in range(t["reps"]):
                if t["dist"] == "uniform" and t["cluster"] == "scaled":
                    seed = t["seed0"] + 10 * n + k
                else:
                    seed = t["seed0"] + 100 * n + k
                code = {"uniform": "u", "lognormal": "ln", "trace": "tr"}[t["dist"]]
                spec = {"name": f"{set_name}_{code}_n{n:04d}_k{k:02d}", "cluster": t["cluster"],
                        "dist": t["dist"], "n": n, "seed": seed, "scenario": set_name}
                if t["dist"] == "trace":
                    spec["start"] = t["start0"] + t["n_offset"] * ni + t["k_offset"] * k
                specs.append(spec)
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "scenarios.yaml"))
    ap.add_argument("--trace", required=True, help="path to the NASA iPSC SWF log (.swf.gz)")
    ap.add_argument("--out", default=str(ROOT / "results" / "instances"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    digest = hashlib.sha256(Path(args.trace).read_bytes()).hexdigest()
    if digest != cfg["trace"]["sha256"]:
        raise SystemExit(f"trace checksum mismatch: {digest}")
    runtimes = load_swf_runtimes(Path(args.trace))
    out = Path(args.out)
    dev = [dict(s, scenario="dev") for s in cfg["dev"]]
    for group, specs in (("dev", dev), ("test", test_specs(cfg))):
        for spec in specs:
            inst = make_instance(spec["name"], spec, trace_runtimes=runtimes)
            inst.save(out / group / f"{spec['name']}.json")
        print(f"{group}: {len(specs)} instances -> {out / group}")


if __name__ == "__main__":
    main()
