"""用训练好的 Pod LoRA 生成成品图（不再默认白底，改为多场景）。

与 17_color_test.py 的区别：
  - 不再把 "white background"/"three-stripe" 写死进模板（那会把颜色冲掉）
  - 提示词直接用数据集里的概念描述（cream / mint green / lavender / yellow stripe），
    让 trigger 与颜色一起被召回
  - 多个场景 + 多 seed，输出单图与拼图，便于直接看结果
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

# pod_lora.py 在上一级目录（experiments/pod_lora/）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pod_lora import PodLoRAPatch, get_target_modules  # noqa: E402

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
_LOCAL_SD15 = Path(r"C:\Users\jaggar\Projects\supertuner\.hf_home\sd15_local")

# 概念描述来自数据集 caption，颜色词保留，场景另行替换
CONCEPT = (
    "one single cream chunky platform low-top, mint green side panels, "
    "lavender suede toe cap and heel, thin yellow side stripe, mint green laces"
)

NEGATIVE = "two shoes, a pair of shoes, duplicate, mirrored, extra shoe, blurry, text, watermark"

SCENES = [
    ("studio", "on a seamless light grey studio backdrop, soft product lighting, centred"),
    ("canal", "on a concrete ledge beside a canal, green trees and overcast sky behind"),
    ("asphalt", "on grey asphalt pavement, three-quarter angle, daylight"),
    ("grass", "resting on short green grass in a park, soft daylight"),
    ("bench", "on the green wooden slats of a park bench, natural light"),
    ("brick", "on a concrete step in front of a red brick wall, daylight"),
]


def contact_sheet(paths: list[Path], out: Path, cols: int = 3) -> None:
    if not paths:
        return
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w, h = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    pad = 6
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), (245, 245, 245))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        sheet.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    sheet.save(out)
    print(f"[sheet] {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", type=Path, required=True, help="directory holding checkpoint-<n>.pt")
    p.add_argument("--ckpt", default="final", help="step number, or 'final' = last checkpoint")
    p.add_argument("--trigger", default="podshoe")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=7.0)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--seeds", default="42")
    p.add_argument("--scenes", default="studio,asphalt,grass,bench")
    p.add_argument("--model", default=None, help="SD 底座路径或 repo id（默认优先本地缓存目录）")
    args = p.parse_args()

    base_model = args.model or (str(_LOCAL_SD15) if _LOCAL_SD15.exists() else BASE_MODEL)
    print(f"[model] {base_model}")

    if args.ckpt == "final":
        cands = sorted(args.ckpt_dir.glob("checkpoint-*.pt"), key=lambda f: int(f.stem.split("-")[1]))
        if not cands:
            raise FileNotFoundError(f"no checkpoint-*.pt under {args.ckpt_dir}")
        ckpt_path = cands[-1]
    else:
        ckpt_path = args.ckpt_dir / f"checkpoint-{args.ckpt}.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    print(f"[ckpt] {ckpt_path} (step={state['step']})")

    pipe = StableDiffusionPipeline.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, safety_checker=None, feature_extractor=None
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    targets = get_target_modules(pipe.unet, ["to_q", "to_k", "to_v", "to_out.0"])
    patch = PodLoRAPatch(pipe.unet, targets, rank=4, alpha=1.0).to("cuda", dtype=torch.bfloat16)
    # 早期 checkpoint 把整个 UNet 也序列化进去了，这里只取 adapter 自己的参数
    adapter_state = {k: v for k, v in state["adapter_state_dict"].items() if not k.startswith("model.")}
    missing, unexpected = patch.load_state_dict(adapter_state, strict=False)
    if missing:
        raise SystemExit(f"adapter state missing keys: {missing[:5]}")
    if unexpected:
        print(f"[warn] unexpected keys: {unexpected[:5]}")
    pipe.unet.set_lora_scale(args.scale)
    print(f"[lora] targets={len(targets)} scale={args.scale}")

    wanted = [s.strip() for s in args.scenes.split(",") if s.strip()]
    scene_map = dict(SCENES)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    total = len(wanted) * len(seeds)
    i = 0
    for seed in seeds:
        for name in wanted:
            scene = scene_map.get(name)
            if scene is None:
                raise KeyError(f"unknown scene {name}")
            prompt = f"{args.trigger} sneaker, {CONCEPT}, {scene}"
            gen = torch.Generator(device="cuda").manual_seed(seed)
            t0 = time.time()
            img = pipe(
                prompt,
                negative_prompt=NEGATIVE,
                num_inference_steps=args.steps,
                guidance_scale=args.cfg,
                generator=gen,
                width=args.size,
                height=args.size,
            ).images[0]
            i += 1
            path = args.out_dir / f"{name}_s{seed}.png"
            img.save(path)
            made.append(path)
            print(f"[{i}/{total}] {name} seed={seed} {time.time() - t0:.1f}s -> {path.name}", flush=True)

    contact_sheet(made, args.out_dir / "sheet.png", cols=2 if len(made) <= 4 else 3)
    del patch, pipe
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
