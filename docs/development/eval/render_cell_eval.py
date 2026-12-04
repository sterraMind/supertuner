#!/usr/bin/env python3
"""Render one LoRA cell's eval prompts into mp4s through Fizgig preview worker.

Reads a frozen prompt set (video_eval_h3_v1.json), writes one job.json per prompt,
runs the preview worker (batch, sequential), then assembles each preview's .clip
frames into a 24fps mp4. Sampling config is frozen (turbo 6 steps / strength 0.75 /
CFG 1.0) so CLIP/VBench scores are attributable to training, not sampling.

Usage (on product, from /mnt/vdb/fizgig/repo):
  venv/bin/python render_cell_eval.py \
    --lora /mnt/vdb/fizgig/outputs/M1-sunset.safetensors \
    --prompts /mnt/vdb/fizgig/eval/video_eval_h3_v1.json \
    --out /mnt/vdb/fizgig/eval/clips/M1

Note: preview worker caps clip previews at 22 frames on 24GB (17n+5 grid), so
rendered clips are 22 frames regardless of the training frame count. This is a
fixed evaluation size across all cells, which is what comparability needs.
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
# the running matrix chain behaves identically when it does not set them.
REPO = Path(os.environ.get("SUPERTUNER_FIZGIG_ROOT", "/mnt/vdb/fizgig/repo"))
M = Path(os.environ.get("SUPERTUNER_H3_MODELS_DIR", str(REPO / "user_data/models")))
JOBS = Path(os.environ.get("SUPERTUNER_FIZGIG_JOBS", "/mnt/vdb/fizgig/preview-jobs-matrix"))


def load_prompts(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["prompts"] if isinstance(data, dict) else data


def assemble_mp4(clip_dir, dst, fps=24):
    frames = sorted(clip_dir.glob("f*.jpg"))
    if not frames:
        return False, 0
    h, w = cv2.imread(str(frames[0])).shape[:2]
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-v", "error", "-f", "image2pipe", "-r", str(fps), "-i", "pipe:0",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        # Write each source frame exactly once. The previous version wrote every
        # frame twice, which turned a 12-frame preview into a 24-frame mp4 and
        # played the motion back at half speed. Duplicated frames distort
        # motion-quality judging, so the mp4 now holds the worker's real frames.
        img = cv2.imread(str(f))
        p.stdin.write(cv2.imencode(".jpg", img)[1].tobytes())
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
            "output_name": f"eval_{pr['id']}",
            "prompts": [pr["prompt"]],
            "negative": "",
            "seed": 42,
            "width": args.width,
            "height": args.height,
            "steps": 6,
            "cfg": 1.0,
            "turbo": 0.75,
            "look": 0,
            "strengths": "",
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

    # assemble every .clip dir into an mp4, keep the mid PNG
    manifest = []
    for clip_dir in sorted(args.out.glob("*.clip")):
        dst = args.out / f"{clip_dir.stem}.mp4"
        ok, n = assemble_mp4(clip_dir, dst)
        cap = cv2.VideoCapture(str(dst)) if ok else None
        manifest.append({
            "name": clip_dir.stem,
            "mp4": str(dst) if ok else None,
            "src_frames": n,
            "fps": round(cap.get(cv2.CAP_PROP_FPS), 3) if cap else None,
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap else None,
        })
        if cap:
            cap.release()

    (args.out / "manifest.json").write_text(json.dumps({
        "lora": str(args.lora), "prompt_set": str(args.prompts),
        "sampling": "turbo v4 EMA / 6 steps / strength 0.75 / CFG 1.0 / worker frames (no duplication)",
        "clips": manifest,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.out / 'manifest.json'} ({len(manifest)} clips)")


if __name__ == "__main__":
    sys.exit(main())
