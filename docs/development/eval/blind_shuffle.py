#!/usr/bin/env python3
"""Generate blinded A/B and cross-cell ranking materials for stage-2 H3 blind eval.

Reads the per-cell manifests produced by render_cell_eval.py and the frozen prompt
set, then builds three rounds of ANONYMOUS mp4s plus a mapping table that must not
be revealed until scoring is done. Pure file operations; no GPU, no Fizgig.

Rounds (see docs/development/eval/blind-eval-protocol.md):
  R1 adherence A/B : base(no LoRA) vs cell LoRA, same prompt+seed, random left/right.
  R2 quality rank  : the 6 cells for one prompt, shuffled and relabelled 1..6.
  R3 concept recall: in-domain sunset prompts across cells, shuffled 1..6.

Usage (on product, mp4s live there):
  venv/bin/python blind_shuffle.py \
    --clips-root /mnt/vdb/fizgig/eval/clips \
    --prompts /mnt/vdb/fizgig/eval/video_eval_h3_v1.json \
    --out /mnt/vdb/fizgig/eval/blind \
    --seed 20261129

R1 is skipped (with a warning) unless --base points at a manifest of base (scale=0)
renders. Render those first with render_cell_eval.py --scale 0 --lora "".
"""
import argparse
import json
import random
import re
import shutil
import sys
from pathlib import Path

DEFAULT_CELLS = ["M1", "M2", "M3", "M4", "M5", "M6"]


def load_prompts(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["prompts"] if isinstance(data, dict) else data
    return {p["id"]: p for p in items}


def load_manifest(cell_dir):
    mf = cell_dir / "manifest.json"
    if not mf.exists():
        return {}
    data = json.loads(mf.read_text(encoding="utf-8"))
    # name looks like eval_{prompt_id}_e000001_00_{timestamp}_{seed}
    out = {}
    for c in data.get("clips", []):
        m = re.match(r"eval_(.+)_e\d+_\d+_\d+_\d+$", c["name"])
        if not m or not c.get("mp4"):
            continue
        out[m.group(1)] = Path(c["mp4"])
    return out


def copy_anon(src, dst_dir, label):
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / f"{label}.mp4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-root", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=None,
                    help="optional manifest.json of base (no LoRA) renders for R1")
    ap.add_argument("--cells", nargs="+", default=None,
                    help="cell directory names under clips-root (default: M1-M6)")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    cells = args.cells if args.cells else list(DEFAULT_CELLS)
    prompts = load_prompts(args.prompts)
    per_cell = {c: load_manifest(args.clips_root / c) for c in cells}
    present_cells = [c for c in cells if per_cell[c]]
    if not present_cells:
        print("ERROR: no cell manifests found under", args.clips_root, file=sys.stderr)
        return 2

    mapping = {"seed": args.seed, "cells_present": present_cells, "rounds": {}}
    rnd = random.Random(args.seed)
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    for r in ("round1", "round2", "round3"):
        (out / r).mkdir(parents=True)

    # ---- Round 1: adherence A/B (base vs each cell's LoRA) ----
    base = load_manifest(args.base.parent) if args.base and args.base.exists() else {}
    if not base:
        print("WARN: R1 skipped — no base renders. Pass --base <dir>/manifest.json "
              "(render with render_cell_eval.py --scale 0).", file=sys.stderr)
        mapping["rounds"]["round1"] = {"status": "skipped", "reason": "no base renders"}
    else:
        r1 = {}
        pair_no = 0
        for pid, pdata in prompts.items():
            for cell in present_cells:
                if pid not in per_cell[cell] or pid not in base:
                    continue
                pair_no += 1
                anon_a = rnd.choice([True, False])  # True: A=base, B=lora
                pair_id = f"pair{pair_no:03d}_{pid}_{cell}"
                d = out / "round1" / pair_id
                if anon_a:
                    copy_anon(base[pid], d, "A")
                    copy_anon(per_cell[cell][pid], d, "B")
                    a_src, b_src = "base", f"{cell}_lora"
                else:
                    copy_anon(per_cell[cell][pid], d, "A")
                    copy_anon(base[pid], d, "B")
                    a_src, b_src = f"{cell}_lora", "base"
                r1[pair_id] = {"prompt_id": pid, "cell": cell,
                               "A": a_src, "B": b_src,
                               "expected_attributes": pdata.get("expected_attributes", [])}
        mapping["rounds"]["round1"] = {"status": "ok", "pairs": len(r1), "map": r1}

    # ---- Round 2: cross-cell quality ranking, one prompt each ----
    r2 = {}
    for pid, pdata in prompts.items():
        cells = [c for c in present_cells if pid in per_cell[c]]
        if len(cells) < 2:
            continue
        order = cells[:]
        rnd.shuffle(order)
        d = out / "round2" / pid
        slot = {}
        for rank, cell in enumerate(order, 1):
            copy_anon(per_cell[cell][pid], d, str(rank))
            slot[str(rank)] = cell
        r2[pid] = {"slots": slot, "expected_attributes": pdata.get("expected_attributes", [])}
    mapping["rounds"]["round2"] = {"status": "ok", "prompts": len(r2), "map": r2}

    # ---- Round 3: in-domain sunset concept recall across cells ----
    r3 = {}
    for pid, pdata in prompts.items():
        if "in_domain" not in pid:
            continue
        cells = [c for c in present_cells if pid in per_cell[c]]
        if not cells:
            continue
        order = cells[:]
        rnd.shuffle(order)
        d = out / "round3" / pid
        slot = {}
        for rank, cell in enumerate(order, 1):
            copy_anon(per_cell[cell][pid], d, str(rank))
            slot[str(rank)] = cell
        r3[pid] = {"slots": slot}
    mapping["rounds"]["round3"] = {"status": "ok", "prompts": len(r3), "map": r3}

    (out / "blind_map.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BLIND_MATERIALS_READY out={out}")
    print(f"  cells={present_cells}")
    print(f"  R1 pairs={mapping['rounds']['round1'].get('pairs', 'skipped')}")
    print(f"  R2 prompts={mapping['rounds']['round2'].get('prompts', 0)}")
    print(f"  R3 prompts={mapping['rounds']['round3'].get('prompts', 0)}")
    print(f"  mapping (DO NOT PUBLISH): {out / 'blind_map.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
