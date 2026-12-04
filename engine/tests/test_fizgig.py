"""FizgigBackend compile tests.

The Fizgig backend is the control-plane surface for the validated MiniMax-H3
LoRA path (docs/research/14). It must compile a spec into the exact Fizgig CLI
argv that was run on ``ssh product`` without depending on torch, weights, or a
remote box. Every path comes from env; nothing here is allowed to hardcode a
product-specific directory.
"""

from __future__ import annotations

from pathlib import Path

from supertuner_engine.backends.fizgig import FizgigBackend
from supertuner_engine.compiler import compile_spec
from supertuner_engine.config import EngineConfig
from supertuner_engine.plugins import load_registry
from supertuner_engine.schema import (
    Adapter,
    DatasetKind,
    DatasetSpec,
    OutputSpec,
    RunConfig,
    RunSpec,
    Stage,
)

H3_ROLE_FILES = (
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "vae/minimax_h3_video_vae_int8_convrot.safetensors",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "minimax_h3_training_adapter_v3.safetensors",
    "minimax_h3_turbo_v4_step600.safetensors",
)


def _make_ctx(tmp_path: Path):
    paths = {
        "SUPERTUNER_HOME": str(tmp_path / "home"),
        "SUPERTUNER_MODELS_DIR": str(tmp_path / "models"),
        "SUPERTUNER_DATASETS_DIR": str(tmp_path / "datasets"),
        "SUPERTUNER_CACHE_DIR": str(tmp_path / "cache"),
    }
    return EngineConfig.from_env(paths).context(tmp_path / "run")


def _h3_spec(**config_kw) -> RunSpec:
    config_kw.setdefault("family", "minimax-h3")
    config_kw.setdefault("name", "h3-video-lora")
    config_kw.setdefault("stage", Stage.SFT)
    return RunSpec(
        config=RunConfig(**config_kw),
        dataset=DatasetSpec(path="clips", kind=DatasetKind.VIDEO, format="directory"),
        output=OutputSpec(dir="out"),
        backend="fizgig",
    )


def test_manifest_is_explicit_only_and_limited_to_h3():
    backend = FizgigBackend()
    manifest = backend.manifest
    assert manifest.id == "fizgig"
    assert manifest.kind == "backend"
    assert manifest.families == ["minimax-h3"]
    # Explicit-only: the default video backend stays musubi.
    assert manifest.enabled is False
    assert "train.video.lora" in manifest.capabilities


def test_auto_select_still_picks_musubi_for_h3(tmp_path):
    """Registering fizgig must not change the default video backend."""
    registry = load_registry()
    spec = _h3_spec()
    spec = spec.model_copy(update={"backend": None})  # no explicit backend
    selection = registry.select(spec)
    assert selection.backend is not None
    assert selection.backend.manifest.id == "musubi"


def test_explicit_fizgig_selection_works_despite_disabled(tmp_path):
    """Explicit backend=fizgig must resolve even though enabled is False."""
    registry = load_registry()
    spec = _h3_spec()
    selection = registry.select(spec)
    assert selection.backend is not None
    assert selection.backend.manifest.id == "fizgig"


def test_compile_train_argv_has_load_bearing_flags(tmp_path):
    ctx = _make_ctx(tmp_path)
    spec = _h3_spec(lora_rank=32, lora_alpha=32)
    plan = compile_spec(spec, ctx)

    assert plan.execution.backend == "fizgig"
    step_ids = [step.id for step in plan.execution.steps]
    assert step_ids == ["prepare", "cache-text", "cache-latents", "train", "preview"]

    train = next(step for step in plan.execution.steps if step.id == "train")
    assert train.command is not None
    cmd = train.command
    # Load-bearing: auto budget (hand-written swap=0 OOMs on step 0).
    assert cmd[cmd.index("--blocks_to_swap") + 1] == "-1"
    # Load-bearing: de-distill adapter (H3 checkpoints are CFG distilled).
    assert cmd[cmd.index("--training_adapter") + 1].endswith(
        "minimax_h3_training_adapter_v3.safetensors"
    )
    assert cmd[cmd.index("--family_option") + 1] == "H3_TREAD=1"
    assert cmd[cmd.index("--precision") + 1] == "auto"
    # lora_rank/alpha flow from TrainSpec.
    assert cmd[cmd.index("--network_dim") + 1] == "32"
    assert cmd[cmd.index("--network_alpha") + 1] == "32"


def test_compile_uses_env_overridden_paths_not_hardcoded(tmp_path):
    models = tmp_path / "h3weights"
    models.mkdir()
    for rel in H3_ROLE_FILES:
        (models / rel).parent.mkdir(parents=True, exist_ok=True)
        (models / rel).write_text("stub", encoding="utf-8")

    import os

    prev = {
        "SUPERTUNER_FIZGIG_ROOT": os.environ.get("SUPERTUNER_FIZGIG_ROOT"),
        "SUPERTUNER_H3_MODELS_DIR": os.environ.get("SUPERTUNER_H3_MODELS_DIR"),
    }
    try:
        os.environ["SUPERTUNER_FIZGIG_ROOT"] = str(tmp_path / "fizgig")
        os.environ["SUPERTUNER_H3_MODELS_DIR"] = str(models)
        ctx = _make_ctx(tmp_path)
        plan = compile_spec(_h3_spec(), ctx)
    finally:
        for key, value in prev.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    assert plan.execution.backend == "fizgig"
    # Weights resolved from the env dir -> no W_FIZGIG_MODEL_PATHS warning.
    codes = {issue.code for issue in plan.execution.issues}
    assert "W_FIZGIG_MODEL_PATHS" not in codes
    train = next(step for step in plan.execution.steps if step.id == "train")
    assert train.command is not None
    assert train.command[train.command.index("--dit") + 1] == str(
        models / H3_ROLE_FILES[0]
    )


def test_compile_warns_on_missing_weights(tmp_path):
    ctx = _make_ctx(tmp_path)  # no SUPERTUNER_H3_MODELS_DIR -> default dir is empty
    plan = compile_spec(_h3_spec(), ctx)
    codes = {issue.code for issue in plan.execution.issues}
    assert "W_FIZGIG_MODEL_PATHS" in codes


def test_full_finetune_refused(tmp_path):
    ctx = _make_ctx(tmp_path)
    plan = compile_spec(_h3_spec(adapter=Adapter.NONE), ctx)
    codes = [issue.code for issue in plan.execution.issues if issue.severity == "error"]
    assert "E_VIDEO_FULL_UNSUPPORTED" in codes


def test_run_refuses_local_execution(tmp_path):
    """run/run_step must not fake local execution of a remote-training backend."""
    from supertuner_engine.events import NullEmitter

    ctx = _make_ctx(tmp_path)
    spec = _h3_spec()
    plan = compile_spec(spec, ctx)

    backend = FizgigBackend()
    emit = NullEmitter()
    backend.run(spec, plan, ctx, emit)  # must not raise
    rc = backend.run_step(spec, plan.execution.steps[0], ctx, emit)
    assert rc == 1


def test_validated_124_frames_800x448_compiles_clean(tmp_path):
    """The geometry that actually trained on 24 GB must raise no geometry issue."""
    ctx = _make_ctx(tmp_path)
    spec = _h3_spec(width=800, height=448, frames=124)
    plan = compile_spec(spec, ctx)
    codes = {issue.code for issue in plan.execution.issues}
    assert "E_H3_FRAMES_GRID" not in codes
    assert "W_H3_DURATION_EXPERIMENTAL" not in codes
    assert "W_H3_RESOLUTION_ABOVE_MEASURED" not in codes


def test_short_duration_warns_that_backends_disagree(tmp_path):
    """73 frames trains in Fizgig but musubi refuses it: the spec must say so."""
    ctx = _make_ctx(tmp_path)
    spec = _h3_spec(width=800, height=448, frames=73)
    plan = compile_spec(spec, ctx)
    issue = next(
        i for i in plan.execution.issues if i.code == "W_H3_DURATION_EXPERIMENTAL"
    )
    assert issue.severity == "warning"
    assert "ValueError" in issue.message
    assert "5" in issue.message


def test_non_grid_frame_count_is_an_error(tmp_path):
    """A frame count off the 17n+5 grid cannot be encoded by the H3 VAE clock."""
    ctx = _make_ctx(tmp_path)
    spec = _h3_spec(width=800, height=448, frames=100)
    plan = compile_spec(spec, ctx)
    errors = [i for i in plan.execution.issues if i.severity == "error"]
    assert any(i.code == "E_H3_FRAMES_GRID" for i in errors)


def test_resolution_above_measured_ceiling_warns_about_silent_downgrade(tmp_path):
    """1376x768 x 124 OOMs and Fizgig silently caches latents at 800x448 instead."""
    ctx = _make_ctx(tmp_path)
    spec = _h3_spec(width=1376, height=768, frames=124)
    plan = compile_spec(spec, ctx)
    issue = next(
        i for i in plan.execution.issues if i.code == "W_H3_RESOLUTION_ABOVE_MEASURED"
    )
    assert "800x448" in issue.message
    assert "1376x768" in issue.message


def test_compiler_refuses_to_plan_geometry_errors(tmp_path):
    """The compile report must be non-feasible when geometry is invalid."""
    ctx = _make_ctx(tmp_path)
    spec = _h3_spec(width=800, height=448, frames=100)
    plan = compile_spec(spec, ctx)
    assert plan.feasible is False
