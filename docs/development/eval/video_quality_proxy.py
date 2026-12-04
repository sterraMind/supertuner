"""H3 matrix video质量代理指标（CPU-only）。

背景：原计划用 VBench 6 维做质量验收，但 dev4090 的 Ubuntu-24.04 发行版被 unregister，
VBench 环境随之删除（见 docs/research/09 与 docs/research/14）。在 VBench 重建前，
用下面四个可复现的客观指标作为质量维度的临时观测量：

1. flicker       相邻帧亮度平均绝对差 / 平均亮度，越小越稳定（时间一致性代理）
2. sharpness     采样帧拉普拉斯方差均值，越大越锐（成像质量代理）
3. saturation    采样帧 HSV 饱和度均值（色彩丰富度代理）
4. motion        相邻帧 RGB 平均绝对差（原始运动量，用于控制 flicker 的混淆）

这四个指标只反映画面统计特性，不衡量内容是否正确，也不衡量与提示词的一致性。
它们只能用来在格与格之间做相对比较，不能单独判定「质量好」。

用法：
  python video_quality_proxy.py --clips-root /mnt/vdb/fizgig/eval/clips \
      --cells M1,M2,M3,M4,M5,M6,F1,F2,F3 --out quality_proxy.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import cv2
import numpy as np


def _sample_indices(n: int, k: int = 8) -> list[int]:
    if n <= 0:
        return []
    if n <= k:
        return list(range(n))
    return [int(round(i * (n - 1) / (k - 1))) for i in range(k)]


def measure_one(path: Path, sample: int = 8) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"error": "cannot_open"}
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr)
    cap.release()
    if len(frames) < 2:
        return {"error": "too_few_frames", "frames": len(frames)}

    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    hsv = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in frames]

    gray_mean = float(np.mean([g.mean() for g in gray])) or 1.0
    flicker = float(np.mean([np.abs(gray[i + 1] - gray[i]).mean() for i in range(len(gray) - 1)])) / gray_mean
    motion = float(np.mean([np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)).mean()
                           for i in range(len(frames) - 1)]))
    idx = _sample_indices(len(frames), sample)
    sharpness = float(np.mean([cv2.Laplacian(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                              for i in idx]))
    saturation = float(np.mean([hsv[i][:, :, 1].mean() for i in idx]))
    return {
        "frames": len(frames),
        "flicker": flicker,
        "sharpness": sharpness,
        "saturation": saturation,
        "motion": motion,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-root", required=True)
    ap.add_argument("--cells", required=True, help="逗号分隔的格号")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.clips_root)
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    report = {"clips_root": str(root), "sample": args.sample, "cells": {}}

    for cell in cells:
        cdir = root / cell
        if not cdir.is_dir():
            report["cells"][cell] = {"error": "missing_dir"}
            continue
        items = []
        for mp4 in sorted(cdir.glob("*.mp4")):
            m = measure_one(mp4, args.sample)
            m["name"] = mp4.name
            items.append(m)
        ok = [i for i in items if "error" not in i]
        if not ok:
            report["cells"][cell] = {"error": "no_valid_clips", "n": len(items)}
            continue
        agg = {}
        for key in ("flicker", "sharpness", "saturation", "motion"):
            vals = [i[key] for i in ok]
            agg[key] = {
                "mean": st.mean(vals),
                "median": st.median(vals),
                "stdev": st.pstdev(vals) if len(vals) > 1 else 0.0,
                "min": min(vals),
                "max": max(vals),
            }
        report["cells"][cell] = {
            "n_clips": len(ok),
            "n_frames": ok[0]["frames"],
            "agg": agg,
            "per_clip": ok,
        }
        a = agg["flicker"]["median"]
        b = agg["sharpness"]["median"]
        c = agg["saturation"]["median"]
        d = agg["motion"]["median"]
        print(cell + ": n=" + str(len(ok)) + " flicker=" + format(a, ".4f") + " sharp=" + format(b, ".1f") + " sat=" + format(c, ".1f") + " motion=" + format(d, ".2f"), flush=True)

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE " + args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
