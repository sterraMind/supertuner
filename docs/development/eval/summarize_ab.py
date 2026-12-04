#!/usr/bin/env python3
"""Summarize third-dimension (clean-end x TREAD) CLIP scores across cells.

Reads clip_scores.json from each requested cell dir under the clips root and
prints a comparison table: mean self-cosine, best_is_self count, and deltas
against the anchor cell (default M6 = clean-end 60 / TREAD ON).

Usage (on product):
  venv/bin/python summarize_ab.py --clips-root /mnt/vdb/fizgig/eval/clips \
    --cells M6 F1 F2 F3 --anchor M6
"""
import argparse
import json
import statistics
import sys
from pathlib import Path


def load_cell(root, cell):
    p = root / cell / "clip_scores.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    rs = [r for r in data.get("results", []) if r.get("self_cosine") is not None]
    if not rs:
        return None
    sc = [r["self_cosine"] for r in rs]
    hits = sum(1 for r in rs if r["best_is_self"])
    return {
        "cell": cell,
        "n": len(rs),
        "mean_self": round(statistics.mean(sc), 4),
        "best_is_self": hits,
        "total": len(rs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-root", type=Path, required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--anchor", default=None, help="anchor cell for deltas")
    args = ap.parse_args()

    rows = []
    for c in args.cells:
        r = load_cell(args.clips_root, c)
        if r:
            rows.append(r)
        else:
            print("WARN: no clip_scores.json for", c, file=sys.stderr)

    anchor = next((r for r in rows if r["cell"] == args.anchor), None)
    header = "cell       n  mean_self  best_is_self   delta"
    print(header)
    for r in rows:
        d = ""
        if anchor and r["cell"] != anchor["cell"]:
            d = "%+.4f" % (r["mean_self"] - anchor["mean_self"])
        print("%-8s %3d %10.4f %7d/%-3d %7s" % (
            r["cell"], r["n"], r["mean_self"], r["best_is_self"], r["total"], d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
