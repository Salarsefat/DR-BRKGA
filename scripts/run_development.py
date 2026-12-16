"""Regenerate the D2–D4 runs used by select_configs.py."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ralb import runner


def main():
    config = yaml.safe_load((ROOT / "configs/development.yaml").read_text())
    paths = sorted(map(str, (ROOT / "results/instances/dev").glob("*.json")))
    if len(paths) != 10:
        raise SystemExit("Run make instances first.")
    for stage, settings in config["stages"].items():
        jobs = runner.build_jobs(paths, base_seed=config["base_seed"], **settings)
        print(f"{stage}: {len(jobs)} jobs", flush=True)
        runner.run_experiment(jobs, ROOT / "results/dev" / stage, workers=2,
                              meta={"stage": stage, "base_seed": config["base_seed"],
                                    "fitness": "v2", **settings})


if __name__ == "__main__":
    main()
