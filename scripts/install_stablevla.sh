#!/usr/bin/env bash
# One-time: StableVLA env pinned to the authors' package versions, plus StableVLA and VLA-Adapter Pro checkpoints.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$PROJECT_ROOT"

LIBERO_SHA=8f1084e3132a39270c3a13ebe37270a43ece2a01
[ -d third_party/LIBERO ] || git clone -q https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout -q "$LIBERO_SHA"

ENV="$HOME/envs/stablevla"
conda config --add envs_dirs "$HOME/envs"
eval "$(conda shell.bash hook)"
[ -d "$ENV" ] || conda create -y -q -p "$ENV" python=3.10.16
conda activate "$ENV"

# Exact pins (e.g. numpy==1.26.4) must resolve from PyPI; torch 2.2.0's PyPI wheels are already CUDA 12.1.
C="-c $PROJECT_ROOT/scripts/constraints-stablevla.txt"
pip install -q $C torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0
pip install -q $C -e stablevla
pip install -q $C -e third_party/LIBERO --config-settings editable_mode=compat
pip install -q $C -r stablevla/experiments/robot/libero/libero_requirements.txt
# imagecorruptions imports pkg_resources, which setuptools 82 removed.
pip install -q $C imagecorruptions ipykernel "setuptools<82"
python -c "import numpy, torch; assert numpy.__version__ == '1.26.4', numpy.__version__; assert torch.cuda.is_available()"

conda env config vars set LIBERO_CONFIG_PATH="$HOME/.libero-standard" -p "$ENV"
conda activate "$ENV"
echo N | python -c "import libero.libero"

# Eval loads only model.safetensors + heads; skip the LoRA adapters and the 2.7 GB VLM backbone.
# huggingface-hub 0.30.2 (authors' pin) predates the `hf` CLI.
huggingface-cli download DAGroup-PKU/StableVLA --include "spatial/*" "long/*" --exclude "*/lora_adapter/*" \
  --local-dir checkpoints/stablevla
# VLA-Adapter baseline: the Pro checkpoints (StableVLA builds on Pro); runs through the same code.
for suite in Spatial-Pro Long-Pro; do
  huggingface-cli download "VLA-Adapter/LIBERO-$suite" --local-dir "checkpoints/vla-adapter/LIBERO-$suite"
done
