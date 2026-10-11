#!/usr/bin/env bash
# 10 episodes (1 per task) on LIBERO-Spatial; prints wall time to size the Step 4 budget.
set -euo pipefail
source "$(dirname "$0")/env.sh"
eval "$(conda shell.bash hook)"
conda activate "$HOME/envs/vla-adapter"
cd "$PROJECT_ROOT/third_party/VLA-Adapter"
mkdir -p "$PROJECT_ROOT/logs"
time python experiments/robot/libero/run_libero_eval.py \
  --use_proprio True \
  --num_images_in_input 2 \
  --use_film False \
  --pretrained_checkpoint "$PROJECT_ROOT/checkpoints/vla-adapter/LIBERO-Spatial-Pro" \
  --task_suite_name libero_spatial \
  --use_pro_version True \
  --num_trials_per_task 1 \
  2>&1 | tee "$PROJECT_ROOT/logs/smoke_vla_adapter_spatial.log"
