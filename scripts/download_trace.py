#!/usr/bin/env python3
"""Download the NASA iPSC/860 workload log used by test set T3 and check its SHA-256.

The log comes from the Parallel Workloads Archive (Feitelson, Tsafrir and Krakov,
J. Parallel Distrib. Comput. 74(10), 2014); this repository does not redistribute it.
The URL and the checksum are read from configs/scenarios.yaml.

    python scripts/download_trace.py            # writes data/NASA-iPSC-1993-3.1-cln.swf.gz
    python scripts/download_trace.py --out /tmp/traces
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "scenarios.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()
    tr = yaml.safe_load(Path(args.config).read_text())["trace"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / tr["file"]
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == tr["sha256"]:
        print(f"{dest} already present, checksum OK")
        return
    print(f"downloading {tr['url']}")
    with urllib.request.urlopen(tr["url"], timeout=120) as resp:
        data = resp.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != tr["sha256"]:
        sys.exit(f"checksum mismatch: got {digest}, expected {tr['sha256']}; file not written")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f"wrote {dest} ({len(data):,} bytes, sha256 OK)")


if __name__ == "__main__":
    main()
