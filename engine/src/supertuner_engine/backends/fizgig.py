"""Fizgig backend: compile MiniMax-H3 video LoRA into Fizgig CLI argv.

Fizgig (https://github.com/shootthesound/Fizgig, Apache-2.0) is the only
trainer with a first-party, pure-PyTorch MiniMax-H3 LoRA path that has been
actually run on a 24 GB consumer card in this project (see
``docs/research/14-h3-video-lora-first-run.md``). This backend does not
re-implement Fizgig. It turns a ``RunSpec`` into the exact ``python -m
fizgig.families.*`` argv that was validated on ``ssh product``.

Design constraints (respect them when editing):

* **No hardcoded product paths.** Every path comes from ``SUPERTUNER_*`` env
  vars (read through ``Context``), with conservative defaults derived from
  the run directory. The compiled argv therefore works on any box once the
  env is set; nothing here is specific to ``/mnt/vdb``.
* **Compile and probe work without torch.** Only ``run_step`` would need the
  training stack, and this backend deliberately refuses local execution:
  the validated training run happens on the remote GPU box, so there is no
  honest local ``train`` step to execute. A compiled plan is for inspection
  and for driving a remote runner, not for ``supertuner-engine run``.
* **The argv flags are load-bearing.** ``--blocks_to_swap -1`` lets Fizgig's
  planner pick the quantization/swap (a hand-written ``0`` OOMs on step 0);
  the de-distill training adapter is mandatory (H3 checkpoints are CFG
  distilled); TREAD keeps clip steps affordable on 24 GB. Do not "simplify"
  these away.

The backend is intentionally not registered in ``builtin_backends()``: the
default H3 video backend stays ``musubi`` (compile-only), and existing golden
tests select by priority. Pass ``backend="fizgig"`` explicitly to use it.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..config import Context
from ..events import Emit
from ..schema import (
    Adapter,
    ExecutionPlan,
    Issue,
    PlanStep,
    PluginManifest,
    RunSpec,
    Stage,
)

BACKEND_ID = "fizgig"
BACKEND_VERSION = "0.1.0"

#: Only the family Fizgig has a validated first-party trainer for.
FIZGIG_FAMILIES: tuple[str, ...] = ("minimax-h3",)

#: Conventional filenames under the models dir (all overridable by env).
#: These mirror the official ``fetch_models --family minimax`` layout.
_ROLE_FILES: dict[str, str] = {
    "dit": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "vae": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
    "text_encoder": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "training_adapter": "minimax_h3_training_adapter_v3.safetensors",
    "speed_lora": "minimax_h3_turbo_v4_step600.safetensors",
}


def fizgig_root(ctx: Context) -> Path | None:
    """Fizgig repo root from ``SUPERTUNER_FIZGIG_ROOT``; None when unset/missing."""
    del ctx  # context is part of the Backend protocol; paths come from env
    raw = os.environ.get("SUPERTUNER_FIZGIG_ROOT", "")
    return Path(raw) if raw else None


def _models_dir(ctx: Context) -> Path:
    """H3 weight directory: explicit env wins, else the family models dir."""
    raw = os.environ.get("SUPERTUNER_H3_MODELS_DIR")
    if raw:
        return Path(raw)
    return ctx.models_dir / "minimax-h3"


def _python(ctx: Context) -> str:
    """Python that owns the Fizgig install (env override, else ``python``)."""
    del ctx
    return os.environ.get("SUPERTUNER_FIZGIG_PYTHON", "python")


class FizgigBackend:
    """Compile-only adapter for the first-party Fizgig H3 LoRA CLI."""

    manifest = PluginManifest(
        id=BACKEND_ID,
        name="Fizgig (MiniMax-H3 LoRA)",
        version=BACKEND_VERSION,
        kind="backend",
        description="把 H3 视频 LoRA 编译成 Fizgig 官方 CLI argv（编译/预览用，不在本机执行训练）",
        capabilities=["train.video.lora"],
        families=list(FIZGIG_FAMILIES),
        entry_point="supertuner_engine.backends.fizgig:FizgigBackend",
        requires=["fizgig (remote)", "torch (remote)"],
        license="Apache-2.0",
        homepage="https://github.com/shootthesound/Fizgig",
        priority=80,
        # Explicit-only: the default video backend stays musubi so existing
        # golden tests and UI defaults do not change.
        enabled=False,
    )

    def probe(self, ctx: Context) -> list[Issue]:
        root = fizgig_root(ctx)
        if root is None:
            return [
                Issue(
                    severity="warning",
                    code="W_FIZGIG_ROOT_UNSET",
                    message="未设置 SUPERTUNER_FIZGIG_ROOT：Fizgig argv 仍可编译，但权重路径只是约定值",
                    hint="把 SUPERTUNER_FIZGIG_ROOT 指向 Fizgig 仓库根目录，SUPERTUNER_H3_MODELS_DIR 指向 H3 权重目录",
                )
            ]
        if not root.is_dir():
            return [
                Issue(
                    severity="warning",
                    code="W_FIZGIG_ROOT_MISSING",
                    message=f"SUPERTUNER_FIZGIG_ROOT={root} 不存在",
                )
            ]
        return [Issue(severity="info", code="I_FIZGIG_FOUND", message=f"Fizgig 仓库：{root}")]

    def supports(self, spec: RunSpec) -> bool:
        return (
            spec.config.family in FIZGIG_FAMILIES
            and spec.config.stage in (Stage.SFT, Stage.PRETRAIN)
            and spec.config.adapter in (Adapter.LORA, Adapter.QLORA)
        )

    # -- compile -----------------------------------------------------------

    def compile(self, spec: RunSpec, ctx: Context) -> ExecutionPlan:
        cfg = spec.config
        issues: list[Issue] = []
        notes: list[str] = []

        if cfg.family not in FIZGIG_FAMILIES:
            issues.append(
                Issue(
                    severity="error",
                    code="E_FAMILY_UNSUPPORTED",
                    message=f"Fizgig 后端只支持 {', '.join(FIZGIG_FAMILIES)}；得到 '{cfg.family}'",
                    field="config.family",
                )
            )
        if cfg.adapter == Adapter.NONE:
            issues.append(
                Issue(
                    severity="error",
                    code="E_VIDEO_FULL_UNSUPPORTED",
                    message="Fizgig H3 路径只验证过 LoRA；全参未验证",
                    field="config.adapter",
                )
            )
        if cfg.stage not in (Stage.SFT, Stage.PRETRAIN):
            issues.append(
                Issue(
                    severity="error",
                    code="E_STAGE_UNSUPPORTED",
                    message=f"Fizgig 后端不支持 stage={cfg.stage.value}",
                    field="config.stage",
                )
            )

        models = _models_dir(ctx)
        roles = {name: models / rel for name, rel in _ROLE_FILES.items()}
        missing = [f"{name}: {path}" for name, path in roles.items() if not path.exists()]
        if missing:
            issues.append(
                Issue(
                    severity="warning",
                    code="W_FIZGIG_MODEL_PATHS",
                    message="以下权重不存在（远程执行前需就位）：" + "；".join(missing),
                    hint="设置 SUPERTUNER_H3_MODELS_DIR 指向 fetch_models --family minimax 下载的目录",
                )
            )

        steps: list[PlanStep] = []
        py = _python(ctx)

        # dataset TOML + sample prompts are prepared by the caller; this step
        # documents the expected dataset directory without fabricating argv.
        ds_path = str(Path(spec.dataset.path).expanduser()) if spec.dataset else ""
        steps.append(
            PlanStep(
                id="prepare",
                kind="prepare",
                title="准备 Fizgig 数据集（TOML + caption sidecar）",
                description=(
                    "数据集目录需含 dataset.toml（image_directory + cache_directory）与每段同名 .txt caption。"
                    "片段须严格 24fps、帧数 17n+5、宽高 32 倍数。"
                ),
                command=None,
            )
        )

        cache_steps = [
            (
                "cache-text",
                "缓存 Qwen3-VL-32B 文本条件（NVFP4）",
                [
                    py, "-m", "fizgig.families.cache",
                    "--family", "minimax", "--stage", "text",
                    "--dataset_config", ds_path,
                    "--model", str(roles["text_encoder"]),
                ],
            ),
            (
                "cache-latents",
                "缓存 H3 Video VAE latents（int8）",
                [
                    py, "-m", "fizgig.families.cache",
                    "--family", "minimax", "--stage", "latents",
                    "--dataset_config", ds_path,
                    "--model", str(roles["vae"]),
                ],
            ),
        ]
        if cfg.cache.value in ("both", "text"):
            steps.append(_cache_step(*cache_steps[0]))
        if cfg.cache.value in ("both", "latents"):
            steps.append(_cache_step(*cache_steps[1]))

        train_cmd = [
            py, "-m", "fizgig.families.train",
            "--family", "minimax",
            "--dit", str(roles["dit"]),
            "--vae", str(roles["vae"]),
            "--text_encoder", str(roles["text_encoder"]),
            "--dataset_config", ds_path,
            "--output_dir", str(ctx.output_dir),
            "--output_name", cfg.name,
            "--precision", "auto",
            # Load-bearing: let Fizgig's planner pick quant x swap from free VRAM.
            "--blocks_to_swap", "-1",
            "--network_dim", str(cfg.lora_rank),
            "--network_alpha", str(cfg.lora_alpha),
            "--learning_rate", f"{spec.train.learning_rate:g}",
            "--max_train_epochs", str(spec.train.epochs),
            "--save_every_n_epochs", str(spec.train.epochs),
            "--seed", str(spec.train.seed),
            # Load-bearing: de-distill adapter (H3 checkpoints are CFG distilled).
            "--training_adapter", str(roles["training_adapter"]),
            "--speed_lora", str(roles["speed_lora"]),
            "--family_option", "H3_TREAD=1",
        ]
        steps.append(
            PlanStep(
                id="train",
                kind="train",
                title="Fizgig H3 视频 LoRA 训练",
                description=(
                    "此 argv 由实测配置固化：blocks_to_swap=-1（自动规划）、de-distill 适配器常开、"
                    "TREAD=1。训练在远程 GPU 上执行；本后端不在本机运行 train。"
                ),
                command=train_cmd,
            )
        )

        steps.append(
            PlanStep(
                id="preview",
                kind="export",
                title="Fizgig 预览渲染（静帧为 T=1 健康检查）",
                description="用固定 prompt/seed 渲染静帧；成品视频需在远程用 preview_worker 组装 mp4。",
                command=None,
                optional=True,
            )
        )

        notes.append("Fizgig argv 来自 product 4090 24GB 实测；路径均由 SUPERTUNER_* 环境变量提供，无硬编码。")
        notes.append("本机只做编译与预览；训练请在远程 GPU 用此 argv 执行。")
        return ExecutionPlan(
            backend=BACKEND_ID,
            backend_version=BACKEND_VERSION,
            steps=steps,
            issues=issues,
            notes=notes,
            expected_artifacts=[
                "adapter_model.safetensors",
                "memory_report.json",
                "eval_report.json",
            ],
        )

    # -- execution (deliberately refused locally) --------------------------

    def run(self, spec: RunSpec, plan: ExecutionPlan, ctx: Context, emit: Emit) -> None:
        self._refuse(emit)

    def run_step(self, spec: RunSpec, step: PlanStep, ctx: Context, emit: Emit) -> int:
        self._refuse(emit)
        return 1

    @staticmethod
    def _refuse(emit: Emit) -> None:
        emit.log(
            "error",
            "FizgigBackend 是编译后端：H3 训练在远程 GPU 上执行。"
            "请用 compile 产出的 argv 在 product 上运行，不要用 supertuner-engine run 执行本机训练。",
        )


def _cache_step(step_id: str, title: str, command: list[str]) -> PlanStep:
    return PlanStep(
        id=step_id,
        kind="cache",
        title=title,
        description="预计算后落盘，避免文本编码器/VAE 在训练步驻留显存。",
        command=command,
    )
