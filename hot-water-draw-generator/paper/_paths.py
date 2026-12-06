"""Shared set-up for the paper scripts: import paths and the --data / --out options.

Puts legacy/v1 (reading-level model), legacy/v2 and simulator/ (v3) on the
import path, so the scripts run from any folder.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("legacy/v1", "legacy/v2", "simulator"):
    p = os.path.join(ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)


def data_out():
    """--data: folder with the 12 Edwards House*.txt files (searched recursively).
    --out: folder for results (created if needed)."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "edwards"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a, _ = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True)
    return a.data, a.out
