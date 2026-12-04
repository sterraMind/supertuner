#!/usr/bin/env python3
"""H3 视频 LoRA 提示词遵循度评测（CLIP 文本-帧相似度）。

在 product 上运行：用本地 CLIP 权重（curl 直下，不用 transformers 在线拉），
对每段 clip 均匀采样 N 帧，取图像 embedding 均值，与每条 prompt 的文本 embedding
算 cosine。输出 JSON 到 --out。

依赖：product venv 的 transformers（已验证 CLIPModel 可加载，投影维度 512）。
权重：/mnt/vdb/fizgig/repo/user_data/clip/openai_clip_vit_base_patch32/
     （config/tokenizer/vocab/merges/preprocessor + pytorch_model.bin 605MB）

用法：
  HF_HUB_OFFLINE=1 venv/bin/python docs/development/eval/clip_prompt_adherence.py \
    --clips /mnt/vdb/fizgig/eval/clips/M1 \
    --prompts docs/development/eval/prompts/video_eval_h3_v1.json \
    --clip-dir /mnt/vdb/fizgig/repo/user_data/clip/openai_clip_vit_base_patch32 \
    --out docs/experiments/stage2_clip_M1.json --frames 4

说明：CLIP 是图像-文本模型，对时序不敏感；本脚本只量「文本-画面内容匹配」，
必须与 VBench 6 维 + 人工盲评一起看，不能单独当提示词遵循度结论。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

VIDEO_EXTS = (".mp4", ".mov", ".webm")


def load_prompts(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    prompts = data["prompts"] if isinstance(data, dict) else data
    return prompts


def sample_frames(video_path: Path, n: int):
    """用 OpenCV 均匀采 n 帧，返回 RGB PIL 列表。"""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = sorted(set(int(i * (total - 1) / max(n - 1, 1)) for i in range(n)))
    out = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            out.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, required=True, help="包含 mp4 的目录（每段一个 prompt 对应文件）")
    ap.add_argument("--prompts", type=Path, required=True, help="冻结 prompt 集 json")
    ap.add_argument("--clip-dir", type=Path, required=True, help="本地 CLIP 权重目录")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=4)
    args = ap.parse_args()

    model = CLIPModel.from_pretrained(str(args.clip_dir), local_files_only=True)
    proc = CLIPProcessor.from_pretrained(str(args.clip_dir), local_files_only=True)
    model.eval()

    prompts = load_prompts(args.prompts)
    videos = sorted(p for p in args.clips.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    results = []
    with torch.no_grad():
        # 文本 embedding 一次算完
        texts = [p["prompt"] if isinstance(p, dict) else p for p in prompts]
        t_in = proc(text=texts, return_tensors="pt", padding=True, truncation=True)
        t_emb = model.get_text_features(**t_in)
        t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)

        for vi, vpath in enumerate(videos):
            frames = sample_frames(vpath, args.frames)
            if not frames:
                results.append({"video": vpath.name, "error": "no frames decoded"})
                continue
            i_in = proc(images=frames, return_tensors="pt")
            i_emb = model.get_image_features(**i_in)
            i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
            img_mean = i_emb.mean(dim=0, keepdim=True)
            img_mean = img_mean / img_mean.norm(dim=-1, keepdim=True)
            sims = (img_mean @ t_emb.T).squeeze(0).cpu().numpy()

            # 该 clip 是由哪条 prompt 生成的（文件名含 prompt id），取对角线 cosine
            self_idx = None
            for pi, p in enumerate(prompts):
                pid = p.get("id") if isinstance(p, dict) else None
                if pid and pid in vpath.name:
                    self_idx = pi
                    break
            best_i = int(np.argmax(sims))
            results.append({
                "video": vpath.name,
                "frames_sampled": len(frames),
                "self_prompt_idx": self_idx,
                "self_prompt": texts[self_idx] if self_idx is not None else None,
                "self_cosine": round(float(sims[self_idx]), 4) if self_idx is not None else None,
                "best_prompt_idx": best_i,
                "best_prompt": texts[best_i],
                "best_cosine": round(float(sims[best_i]), 4),
                "best_is_self": (best_i == self_idx) if self_idx is not None else None,
                "all_cosines": [round(float(s), 4) for s in sims],
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "prompt_set": str(args.prompts),
        "clip_dir": str(args.clips),
        "n_videos": len(videos),
        "n_prompts": len(prompts),
        "model": "openai/clip-vit-base-patch32 (local)",
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.out} ({len(videos)} videos, {len(prompts)} prompts)")


if __name__ == "__main__":
    main()
