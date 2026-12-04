#!/usr/bin/env bash
# 第三维定稿轮单格训练器（clean-end × TREAD 的 A/B）。
# 与 train_matrix_cell.sh 唯一差别：新增 lownoise_pct / tread 两个家族参数，
# 并把数据集路径改成按帧数独立命名（sunset_9_f124），避免与 73 帧的同 N 集共用。
# Usage: bash train_ab_cell.sh F1 124 30 7 8 1
#        (cell_id, frames, n_clips, epochs, lownoise_pct, tread)
set -u
CELL="$1"; FRAMES="$2"; NCLIPS="$3"; EPOCHS="$4"; LOWN="$5"; TREAD="$6"
OUTNAME="${7:-${CELL}-sunset}"

FIZGIG_ROOT="${SUPERTUNER_FIZGIG_ROOT:-/mnt/vdb/fizgig/repo}"
M="${SUPERTUNER_H3_MODELS_DIR:-${FIZGIG_ROOT}/user_data/models}"
DATA_ROOT="${SUPERTUNER_FIZGIG_DATASETS:-/mnt/vdb/fizgig/datasets}"
OUT="${SUPERTUNER_FIZGIG_OUTPUT:-/mnt/vdb/fizgig/outputs}"
PY="${SUPERTUNER_FIZGIG_PYTHON:-${FIZGIG_ROOT}/venv/bin/python}"
LOG_ROOT="${SUPERTUNER_FIZGIG_LOGDIR:-/mnt/vdb/fizgig}"
DS="${DATA_ROOT}/sunset_${NCLIPS}_f${FRAMES}"
LOG="${LOG_ROOT}/matrix-${CELL}.log"
: > "$LOG"

cd "$FIZGIG_ROOT" || exit 1

echo "=== CELL $CELL frames=$FRAMES clips=$NCLIPS epochs=$EPOCHS lownoise_pct=$LOWN tread=$TREAD dataset=$DS ===" | tee -a "$LOG"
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
  --output_name "$OUTNAME" \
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
  --family_option lownoise_pct="$LOWN" \
  --family_option H3_TREAD="$TREAD" \
  2>&1 | tail -250 | tee -a "$LOG"
echo "TRAIN_RC=${PIPESTATUS[0]}" | tee -a "$LOG"

echo "=== POST ===" | tee -a "$LOG"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv | tee -a "$LOG"
ls -la "$OUT"/${OUTNAME}* 2>/dev/null | tee -a "$LOG"
grep -E "s/step|peak VRAM|avr_loss" "$LOG" | tail -6 | tee -a "$LOG"
echo "TRAIN_DONE $CELL" | tee -a "$LOG"
