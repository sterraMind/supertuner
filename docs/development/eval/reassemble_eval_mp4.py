#!/usr/bin/env python3
"""Re-assemble eval mp4s from the preview worker's .clip frame directories.

CPU only: no GPU, no Fizgig, no re-rendering. Fixes the duplicate-frame bug that
older render_cell_eval.py / render_base_eval.py builds wrote into every mp4
(each source frame was pushed into ffmpeg twice, so a 12-frame preview became a
24-frame mp4 and the motion played at half speed).

For each requested cell directory the script:
  1. reads manifest.json,
  2. finds the matching <clip name>.clip directory of f*.jpg frames,
  3. re-encodes <clip name>.mp4 at 24fps with each frame written once,
  4. moves the previous mp4 into <cell>/mp4-dup-backup/ (nothing is deleted),
  5. rewrites manifest.json with the corrected src_frames / frames counts and
     records the fix in manifest["reassembled"].

Usage (on product):
  venv/bin/python reassemble_eval_mp4.py     --clips-root /mnt/vdb/fizgig/eval/clips --cells BASE M1 M2 M3 M4 M5 M6
  venv/bin/python reassemble_eval_mp4.py --clips-root ... --cells BASE  # one cell
  venv/bin/python reassemble_eval_mp4.py --clips-root ... --dry-run     # report only
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import imageio_ffmpeg


def assemble_mp4(clip_dir, dst, fps=24):
    frames = sorted(clip_dir.glob("f*.jpg"))
    if not frames:
        return False, 0
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-v", "error", "-f", "image2pipe", "-r", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        img = cv2.imread(str(f))
        p.stdin.write(cv2.imencode(".jpg", img)[1].tobytes())
    p.stdin.close()
    p.wait()
    return p.returncode == 0, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-root", type=Path, required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    total = 0
    for cell in args.cells:
        cell_dir = args.clips_root / cell
        mf_path = cell_dir / "manifest.json"
        if not mf_path.exists():
            print(f"SKIP {cell}: no manifest.json", file=sys.stderr)
            continue
        data = json.loads(mf_path.read_text(encoding="utf-8"))
        backup_dir = cell_dir / "mp4-dup-backup"
        changed = 0
        for clip in data.get("clips", []):
            name = clip["name"]
            clip_dir = cell_dir / f"{name}.clip"
            if not clip_dir.is_dir() and name.startswith("eval_"):
                # BASE renders are stored under their preview name
                # base_<fullpid>[_s000].clip, where the manifest renames them
                # to eval_<fullpid>. Try the known base-clip spellings in order.
                fullpid = name[len("eval_"):]
                for cand in (cell_dir / f"base_{fullpid}_s000.clip",
                             cell_dir / f"base_{fullpid}.clip"):
                    if cand.is_dir():
                        clip_dir = cand
                        break
            mp4 = Path(clip["mp4"]) if clip.get("mp4") else cell_dir / f"{name}.mp4"
            if not clip_dir.is_dir():
                print(f"  WARN {cell}/{name}: missing {clip_dir.name}", file=sys.stderr)
                continue
            src_frames = len(list(clip_dir.glob("f*.jpg")))
            if args.dry_run:
                print(f"  {cell}/{name}: src_frames={src_frames} "
                      f"old_mp4_frames={clip.get('frames')} -> new={src_frames}")
                continue
            backup_dir.mkdir(exist_ok=True)
            if mp4.exists():
                mp4.replace(backup_dir / mp4.name)
            ok, n = assemble_mp4(clip_dir, mp4, fps=args.fps)
            if not ok:
                print(f"  ERROR {cell}/{name}: ffmpeg failed", file=sys.stderr)
                continue
            cap = cv2.VideoCapture(str(mp4))
            clip["mp4"] = str(mp4)
            clip["src_frames"] = n
            clip["fps"] = round(cap.get(cv2.CAP_PROP_FPS), 3)
            clip["frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            changed += 1
        if args.dry_run:
            continue
        data["reassembled"] = {
            "at": datetime.now(timezone.utc).isoformat(),
            "by": "reassemble_eval_mp4.py",
            "why": "previous mp4s duplicated every source frame (half-speed playback)",
            "fps": args.fps,
            "backup_dir": str(backup_dir),
        }
        mf_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{cell}: rebuilt {changed} mp4s, backup={backup_dir}")
        total += changed
    print(f"DONE total_rebuilt={total} dry_run={args.dry_run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
