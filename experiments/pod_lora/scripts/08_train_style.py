"""训练 Pod LoRA（SD1.5，768x768，1250 步）。

数据集：目录下 *.png/*.jpg + 同名 .txt caption（自动加 trigger 前缀）。
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pod_lora import PodLoRAPatch, get_target_modules  # noqa: E402

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
_LOCAL_SD15 = Path(r"C:\Users\jaggar\Projects\supertuner\.hf_home\sd15_local")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class SneakerDataset(Dataset):
    def __init__(self, root: Path, tokenizer: CLIPTokenizer, size: int, trigger: str):
        self.tokenizer = tokenizer
        self.size = size
        self.trigger = trigger
        self.samples = []
        for p in sorted(root.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            cap = p.with_suffix(".txt")
            caption = cap.read_text(encoding="utf-8").strip() if cap.exists() else ""
            self.samples.append((p, caption))
        if not self.samples:
            raise FileNotFoundError(f"no images under {root}")
        self.tf = transforms.Compose(
            [
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        path, caption = self.samples[idx]
        img = Image.open(path).convert("RGB")
        px = self.tf(img)
        text = f"{self.trigger} {caption}".strip()
        tok = self.tokenizer(
            text,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {"pixel_values": px, "input_ids": tok.input_ids[0], "caption": text}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--trigger", default="podshoe")
    p.add_argument("--steps", type=int, default=1250)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=768)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--model", default=None, help="SD 底座路径或 repo id（默认优先本地缓存目录）")
    args = p.parse_args()

    model_id = args.model or (str(_LOCAL_SD15) if _LOCAL_SD15.exists() else MODEL_ID)
    print(f"[model] {model_id}")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"
    dtype = torch.bfloat16

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.to(device, dtype).eval()
    text_encoder.to(device, dtype).eval()
    unet.to(device, dtype)
    unet.enable_gradient_checkpointing()

    targets = get_target_modules(unet, ["to_q", "to_k", "to_v", "to_out.0"])
    patch = PodLoRAPatch(unet, targets, rank=args.rank, alpha=args.alpha).to(device, dtype)
    print(f"targets={len(targets)} rank={args.rank} params={sum(p.numel() for p in patch.parameters()):,}")
    unet.set_lora_scale(1.0)

    params = [p for p in patch.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0.0)

    ds = SneakerDataset(args.data_dir, tokenizer, args.resolution, args.trigger)
    print(f"dataset={len(ds)} images")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    it = iter(dl)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    unet.train()
    t0 = time.time()
    loss_ema = None
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        px = batch["pixel_values"].to(device, dtype)
        ids = batch["input_ids"].to(device)

        with torch.no_grad():
            latents = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
        noisy = noise_scheduler.add_noise(latents, noise, timesteps)
        enc = text_encoder(ids, return_dict=False)[0]
        pred = unet(noisy, timesteps, enc, return_dict=False)[0]
        loss = F.mse_loss(pred.float(), noise.float(), reduction="mean") / args.grad_accum
        loss.backward()
        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        loss_ema = loss.item() * args.grad_accum if loss_ema is None else 0.98 * loss_ema + 0.02 * loss.item() * args.grad_accum
        if step % 50 == 0 or step == 1:
            print(f"step {step}/{args.steps} loss={loss_ema:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.time() - t0:.0f}s", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            ck = args.out_dir / f"checkpoint-{step}.pt"
            torch.save({"step": step, "adapter_state_dict": {k: v.cpu() for k, v in patch.state_dict().items()}}, ck)
            print(f"[save] {ck}", flush=True)

    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

