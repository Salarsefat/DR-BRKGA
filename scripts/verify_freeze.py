#!/usr/bin/env python3
"""Check that the code and configurations frozen before the test phase are unchanged.

This script records SHA-256 prefixes of the three
configuration files and of src/ (all .py and .c files, sorted, as computed by
`find src \\( -name '*.py' -o -name '*.c' \\) | sort | xargs sha256sum | sha256sum`).
The second study phase added src/ralb/algorithms/refine.py and registered its two classes
in src/ralb/algorithms/__init__.py; this script removes exactly those additions from a
temporary copy of src/ and recomputes the digest.

    python scripts/verify_freeze.py
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {"configs/algorithms_final.yaml": "1538632fddefbd92",
          "configs/experiments_test.yaml": "34a31e9f5527bff3",
          "configs/scenarios.yaml": "811e34b2fefa7c1e"}
FROZEN_SRC = "14b1e2b5efd890d6"
PHASE2_LINES = [
    "from .refine import RKGAAnchor, RKGARefine\n",
    '    # second study phase: DR-BRKGA with constrained reliability-and-cost refinement\n'
    '    "DR-BRKGA-RC": RKGARefine,\n    "DR-BRKGA-H": RKGAAnchor,\n',
]


def src_digest(src: Path) -> str:
    files = sorted(str(p.relative_to(src.parent)) for p in src.rglob("*")
                   if p.suffix in (".py", ".c") and "__pycache__" not in p.parts)
    # same as: find src ... | sort | xargs sha256sum | sha256sum
    listing = "".join(f"{hashlib.sha256((src.parent / f).read_bytes()).hexdigest()}  {f}\n" for f in files)
    return hashlib.sha256(listing.encode()).hexdigest()[:16]


def main():
    ok = True
    for f, want in FROZEN.items():
        got = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]
        print(f"{f}: {got} ({'OK' if got == want else 'CHANGED'})")
        ok &= got == want
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        shutil.copytree(ROOT / "src", src, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
        (src / "ralb" / "algorithms" / "refine.py").unlink(missing_ok=True)
        init = src / "ralb" / "algorithms" / "__init__.py"
        t = init.read_text()
        for line in PHASE2_LINES:
            t = t.replace(line, "")
        t = t.replace(', "RKGARefine", "RKGAAnchor"]', "]")
        init.write_text(t)
        got = src_digest(src)
    print(f"src/ without the second-phase additions: {got} ({'OK' if got == FROZEN_SRC else 'CHANGED'})")
    ok &= got == FROZEN_SRC
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
