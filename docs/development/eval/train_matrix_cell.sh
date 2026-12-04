#!/usr/bin/env bash
# H3 stage-2 matrix single-cell trainer.
# Usage: bash train_matrix_cell.sh M1 73 9 23
#        (cell_id, frames, n_clips, epochs)
# epochs derived from 200 target steps: ceil(200 / n_clips).
set -u
CELL="$1"; FRAMES="$2"; NCLIPS="$3"; EPOCHS="$4"

# Paths come from the environment; defaults match the validated `product` box so
# the running matrix chain behaves identically when these variables are unset.
# Override SUPERTUNER_FIZGIG_ROOT / SUPERTUNER_H3_MODELS_DIR / SUPERTUNER_FIZGIG_OUTPUT
# / SUPERTUNER_FIZGIG_PYTHON to point at a different box without editing this file.
FIZGIG_ROOT="${SUPERTUNER_FIZGIG_ROOT:-/mnt/vdb/fizgig/repo}"
M="${SUPERTUNER_H3_MODELS_DIR:-${FIZGIG_ROOT}/user_data/models}"
DATA_ROOT="${SUPERTUNER_FIZGIG_DATASETS:-/mnt/vdb/fizgig/datasets}"
OUT="${SUPERTUNER_FIZGIG_OUTPUT:-/mnt/vdb/fizgig/outputs}"
PY="${SUPERTUNER_FIZGIG_PYTHON:-${FIZGIG_ROOT}/venv/bin/python}"
LOG_ROOT="${SUPERTUNER_FIZGIG_LOGDIR:-/mnt/vdb/fizgig}"
DS="${DATA_ROOT}/sunset_${NCLIPS}$([ "$FRAMES" = "73" ] || printf '_f%s' "$FRAMES")"
LOG="${LOG_ROOT}/matrix-${CELL}.log"
: > "$LOG"

cd "$FIZGIG_ROOT"

echo "=== CELL $CELL frames=$FRAMES clips=$NCLIPS epochs=$EPOCHS dataset=$DS ===" | tee -a "$LOG"
echo "=== GPU SNAPSHOT ===" | tee -a "$LOG"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv | tee -a "$LOG"
free -h | head -2 | tee -a "$LOG"
echo "=== DATASET ===" | tee -a "$LOG"
ls "$DS"/*.mp4 2>/dev/null | wc -l | tee -a "$LOG"
find "$DS/cache" -name '*.safetensors' 2>/dev/null | wc -l | tee -a "$LOG"

printf 'a scenic sunset over calm water, warm light, gentle camera drift\n' > "$DS/sample-prompts.txt"

echo "=== TRAIN ===" | tee -a "$LOG"
$PY -m fizgig.families.train \
  --family minimax \
  --dit "$M/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors" \
  --vae "$M/vae/minimax_h3_video_vae_int8_convrot.safetensors" \
  --text_encoder "$M/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
  --dataset_config "$DS/dataset.toml" \
  --output_dir "$OUT" \
  --output_name "${CELL}-sunset" \
  --precision auto \
  --blocks_to_swap -1 \
  --network_dim 32 \
  --network_alpha 32 \
  --learning_rate 1e-4 \
  --max_train_epochs "$EPOCHS" \
  --save_every_n_epochs "$EPOCHS" \
  --seed 42 \
  --training_adapter "$M/minimax_h3_training_adapter_v3.safetensors" \
  --sample_prompts "$DS/sample-prompts.txt" \
  --sample_every_n_epochs "$EPOCHS" \
  --sample_width 768 \
  --sample_height 1376 \
  --sample_steps 8 \
  --sample_cfg_scale 1.0 \
  --speed_lora "$M/minimax_h3_turbo_v4_step600.safetensors" \
  --family_option H3_TREAD=1 \
  2>&1 | tail -250 | tee -a "$LOG"
echo "TRAIN_RC=${PIPESTATUS[0]}" | tee -a "$LOG"

echo "=== POST ===" | tee -a "$LOG"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv | tee -a "$LOG"
ls -la "$OUT"/${CELL}-sunset* 2>/dev/null | tee -a "$LOG"
grep -E "s/step|peak VRAM|avr_loss" "$LOG" | tail -6 | tee -a "$LOG"
echo "TRAIN_DONE $CELL" | tee -a "$LOG"
