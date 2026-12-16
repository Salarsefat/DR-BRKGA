"""Export schedules for the CloudSim Plus replay (``cloudsim-validation``) and compare
its timings with the analytic evaluator."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .core import CoreInstance
from .instance import Instance

REPO = Path(__file__).resolve().parents[2]
JAR = REPO / "cloudsim-validation" / "target" / "cloudsim-replay.jar"


def write_replay_file(path: Path, items):
    """items: iterable of (instance, list of (sched_id, assign, order))."""
    with open(path, "w") as fh:
        for inst, scheds in items:
            if not np.allclose(inst.w, np.round(inst.w)):
                raise ValueError("CloudSim needs integer cloudlet lengths")
            fh.write(f"INST {inst.name} {inst.n} {inst.m}\n")
            fh.write("S " + " ".join(f"{v:.6f}" for v in inst.s) + "\n")
            fh.write("H " + " ".join(str(int(v)) for v in inst.host) + "\n")
            fh.write("W " + " ".join(str(int(round(v))) for v in inst.w) + "\n")
            for sid, a, o in scheds:
                fh.write(f"SCHED {sid} " + " ".join(map(str, np.asarray(a, int))) + " "
                         + " ".join(map(str, np.asarray(o, int))) + "\n")


def run_replay(inp: Path, out: Path, detail: Path | None = None, k_detail: int = 0,
               scale: int = 1, jar: Path = JAR, java: str = "java") -> pd.DataFrame:
    """Run the CloudSim Plus replay. ``scale`` multiplies cloudlet lengths (times are
    divided back), shrinking CloudSim's 0.01-s processing-update floor by that factor."""
    cmd = [java, f"-Dralb.scale={int(scale)}", "-jar", str(jar), str(inp), str(out)]
    if detail is not None:
        cmd += [str(detail), str(k_detail)]
    subprocess.run(cmd, check=True, capture_output=True)
    return pd.read_csv(out, dtype={"id": str})


def analytic_times(inst: Instance, assign, order):
    """Finish time of every cloudlet under the analytic model (start at 0)."""
    ft = np.zeros(inst.m)
    fin = np.empty(inst.n)
    for i in order:
        j = assign[i]
        ft[j] += inst.w[i] / inst.s[j]
        fin[i] = ft[j]
    return fin
