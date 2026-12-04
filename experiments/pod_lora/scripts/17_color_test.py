"""颜色测试：trigger + 显式颜色词，看颜色能否绑到鞋上（s100 / s70）。"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pod_lora import PodLoRAPatch, get_target_modules  # noqa: E402

PROMPT_TEMPLATE = (
    "a {trigger} {color} leather platform sneaker, three-stripe perforated design, "
    "chunky sole, studio product photo, white background"
)

COMBOS = [
    ("navy blue", 1.0),
    ("navy blue", 0.7),
    ("olive green", 1.0),
    ("olive green", 0.7),
    ("burgundy", 1.0),
    ("burgundy", 0.7),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--style-dir", type=Path, required=True)
    p.add_argument("--trigger", default="podshoe")
    p.add_argument("--ckpt", default="final")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=768)
    args = p.parse_args()

    state = torch.load(args.style_dir / f"checkpoint-{args.ckpt}.pt", map_location="cpu", weights_only=True)
    print(f"step={state['step']}")
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.bfloat16
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.safety_checker = None
    targets = get_target_modules(pipe.unet, ["to_q", "to_k", "to_v", "to_out.0"])
    patch = PodLoRAPatch(pipe.unet, targets, rank=4, alpha=1.0).to("cuda", dtype=torch.bfloat16)
    patch.load_state_dict(state["adapter_state_dict"])
    print(f"loaded {len(targets)} targets")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, (color, strength) in enumerate(COMBOS):
        pipe.unet.set_lora_scale(strength)
        prompt = PROMPT_TEMPLATE.format(trigger=args.trigger, color=color)
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        t0 = time.time()
        img = pipe(
            prompt,
            num_inference_steps=args.steps,
            guidance_scale=6.0,
            generator=gen,
            width=args.width,
            height=args.height,
        ).images[0]
        tag = f"c-{color.replace(' ', '')}_s{int(strength * 100):03d}"
        path = args.out_dir / f"{tag}.png"
        img.save(path)
        print(f"[{i + 1}/{len(COMBOS)}] {color} s={strength:.2f} -> {path.name} ({time.time() - t0:.1f}s)", flush=True)

    del patch, pipe
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
