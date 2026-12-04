#!/usr/bin/env python3
"""Split the merged blind-eval CSV into three per-round scores.csv files.

The scoring page exports one CSV with === ROUNDn === separator lines.
blind_eval_stats.py expects round1/scores.csv, round2/scores.csv and
round3/scores.csv inside --blind-dir. This script only splits the file;
it does not change any score value.
"""
import argparse
import csv
import io
import os
import sys

SEPARATORS = {
    "=== ROUND1 ===": 1,
    "=== ROUND2 ===": 2,
    "=== ROUND3 ===": 3,
}

EXPECTED_HEADERS = {
    1: ["pair_id", "choice", "reviewer"],
    2: ["prompt_id", "anon_id", "quality", "motion", "adherence", "reviewer"],
    3: ["prompt_id", "anon_id", "sunset_present", "reviewer"],
}


def read_buckets(path):
    buckets = {1: [], 2: [], 3: []}
    current = None
    with open(path, newline="", encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line in SEPARATORS:
                current = SEPARATORS[line]
                continue
            if current is not None:
                buckets[current].append(raw)
    return buckets


def main():
    ap = argparse.ArgumentParser(description="Split merged h3_blind_scores.csv into per-round scores.csv")
    ap.add_argument("--csv", required=True, help="merged CSV exported by the scoring page")
    ap.add_argument("--blind-dir", required=True, help="target dir holding round1/round2/round3")
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        print("ERROR: csv not found: " + args.csv, file=sys.stderr)
        return 2

    buckets = read_buckets(args.csv)
    for n in (1, 2, 3):
        rows = list(csv.reader(io.StringIO("".join(buckets[n]))))
        if rows:
            header = [c.strip() for c in rows[0]]
            missing = [c for c in EXPECTED_HEADERS[n] if c not in header]
            if missing:
                print("ERROR: ROUND%d header missing %s (got: %s)" % (
                    n, ", ".join(missing), ", ".join(header)), file=sys.stderr)
                return 2
            data = rows[1:]
        else:
            header = EXPECTED_HEADERS[n]
            data = []

        out_dir = os.path.join(args.blind_dir, "round%d" % n)
        os.makedirs(out_dir, exist_ok=True)
        target = os.path.join(out_dir, "scores.csv")
        with open(target, "w", newline="", encoding="utf-8") as g:
            writer = csv.writer(g, lineterminator="\n")
            writer.writerow(header)
            for row in data:
                writer.writerow(row)
        print("ROUND%d -> %s : %d data rows" % (n, target, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
