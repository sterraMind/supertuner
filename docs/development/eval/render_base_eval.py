#!/usr/bin/env python3
"""Render BASE (no-LoRA) eval clips for blind-eval round 1 (adherence A/B).

Fizgig's _render_previews renders each job at multiplier None (1.0) plus every
value in job['strengths']; strength 0.0 == the trainable LoRA contributes nothing,
i.e. the base model. We keep only the _s000 clip as the base counterpart.

Uses the SAME setup.json / prompts / seed / sampling as render_cell_eval.py so the
A/B pair differs only by LoRA-on vs LoRA-off (everything else frozen).

Usage (on product, from /mnt/vdb/fizgig/repo):
  venv/bin/python render_base_eval.py \
    --lora /mnt/vdb/fizgig/outputs/M1-sunset.safetensors \
    --prompts /mnt/vdb/fizgig/eval/video_eval_h3_v1.json \
    --out /mnt/vdb/fizgig/eval/clips/BASE
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg

# Paths come from the environment; defaults match the validated `product` box so
# an invocation without these variables behaves identically.
REPO = Path(os.environ.get("SUPERTUNER_FIZGIG_ROOT", "/mnt/vdb/fizgig/repo"))
M = Path(os.environ.get("SUPERTUNER_H3_MODELS_DIR", str(REPO / "user_data/models")))
JOBS = Path(os.environ.get("SUPERTUNER_FIZGIG_JOBS", "/mnt/vdb/fizgig/preview-jobs-base"))


def load_prompts(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["prompts"] if isinstance(data, dict) else data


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
        # Each source frame is written once (see render_cell_eval.assemble_mp4):
        # duplicating frames halves playback speed and skews motion judging.
        img = cv2.imread(str(f))
        b = cv2.imencode(".jpg", img)[1].tobytes()
        p.stdin.write(b)
    p.stdin.close()
    p.wait()
    return True, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=1376)
    args = ap.parse_args()

    prompts = load_prompts(args.prompts)
    args.out.mkdir(parents=True, exist_ok=True)
    if JOBS.exists():
        shutil.rmtree(JOBS)
    JOBS.mkdir(parents=True)

    (JOBS / "setup.json").write_text(json.dumps({
        "family": "minimax",
        "options": {"preview_frames": 22},
        "precision": "auto",
        "network": {"dim": 32, "alpha": 32, "type": "lora", "factor": 8},
        "paths": {
            "dit": str(M / "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
            "vae": str(M / "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
            "text_encoder": str(M / "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            "speed_lora": str(M / "minimax_h3_turbo_v4_step600.safetensors"),
        },
    }), encoding="utf-8")

    for i, pr in enumerate(prompts):
        (JOBS / f"p{i:02d}.job.json").write_text(json.dumps({
            "family": "minimax",
            "epoch": 1,
            "output_name": f"base_{pr['id']}",
            "prompts": [pr["prompt"]],
            "negative": "",
            "seed": 42,
            "width": args.width,
            "height": args.height,
            "steps": 6,
            "cfg": 1.0,
            "turbo": 0.75,
            "look": 0,
            "strengths": [0.0],   # <-- base render: LoRA multiplier 0
            "lora": str(args.lora),
            "out": str(args.out),
            "network": {"dim": 32, "alpha": 32, "type": "lora", "factor": 8},
        }), encoding="utf-8")

    worker = REPO / "venv/bin/python"
    log = args.out.parent / f"render_{args.out.name}.log"
    with open(log, "w", encoding="utf-8") as lf:
        r = subprocess.run([str(worker), "-m", "fizgig.families.preview_worker",
                            "--setup", str(JOBS / "setup.json"), "--jobs", str(JOBS), "--idle", "5"],
                           cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
    print(f"WORKER_RC={r.returncode} log={log}")

    # only the _s000 clip dirs are the base renders; name them back to prompt id
    manifest = []
    for clip_dir in sorted(args.out.glob("base_*.clip")):
        if "_s000" not in clip_dir.name:
            continue
        pid = clip_dir.name.replace("base_", "", 1).split("_s000")[0]
        frames = sorted(clip_dir.glob("f*.jpg"))
        dst = args.out / f"base_{pid}.mp4"
        ok, n = assemble_mp4(clip_dir, dst) if frames else (False, 0)
        cap = cv2.VideoCapture(str(dst)) if ok else None
        manifest.append({
            "name": f"eval_{pid}",   # matches render_cell_eval.py naming for blind_shuffle
            "mp4": str(dst) if ok else None,
            "src_frames": n,
            "fps": round(cap.get(cv2.CAP_PROP_FPS), 3) if cap else None,
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap else None,
        })
        if cap:
            cap.release()

    (args.out / "manifest.json").write_text(json.dumps({
        "mode": "base (LoRA strength 0.0)", "prompt_set": str(args.prompts),
        "sampling": "turbo v4 EMA / 6 steps / strength 0.75 / CFG 1.0 / 22 frames / lora=0",
        "clips": manifest,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.out / 'manifest.json'} ({len(manifest)} base clips)")


if __name__ == "__main__":
    sys.exit(main())
