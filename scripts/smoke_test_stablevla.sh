#!/usr/bin/env bash
# 10 LIBERO-Spatial episodes. Usage: [CKPT=dir] smoke_test_stablevla.sh [corruption_type severity]
set -euo pipefail
source "$(dirname "$0")/env.sh"
eval "$(conda shell.bash hook)"
conda activate "$HOME/envs/stablevla"
cd "$PROJECT_ROOT/stablevla"
mkdir -p "$PROJECT_ROOT/logs"
CKPT="${CKPT:-$PROJECT_ROOT/checkpoints/stablevla/spatial}"

script=run_libero_eval.py; extra=(); tag=clean
if [ $# -eq 2 ]; then
  script=run_libero_eval_noise.py; extra=(--corruption_type "$1" --corruption_severity "$2"); tag="$1-s$2"
fi

time python "experiments/robot/libero/$script" \
  --use_proprio True \
  --num_images_in_input 2 \
  --use_film False \
  --pretrained_checkpoint "$CKPT" \
  --task_suite_name libero_spatial \
  --use_pro_version True \
  --num_trials_per_task 1 \
  "${extra[@]}" \
  2>&1 | tee "$PROJECT_ROOT/logs/smoke_$(basename "$CKPT")_$tag.log"
