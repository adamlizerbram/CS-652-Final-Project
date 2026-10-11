#!/usr/bin/env bash
# One-time: VLA-Adapter + standard LIBERO env and the Pro Spatial/Long checkpoints (StableVLA builds on Pro).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$PROJECT_ROOT"

VLA_ADAPTER_SHA=23fa0c9c159e2aa04341cdd3e924f44061311060
LIBERO_SHA=8f1084e3132a39270c3a13ebe37270a43ece2a01

clone() { [ -d "$2" ] || git clone -q "$1" "$2"; git -C "$2" checkout -q "$3"; }
clone https://github.com/OpenHelix-Team/VLA-Adapter.git third_party/VLA-Adapter "$VLA_ADAPTER_SHA"
clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO "$LIBERO_SHA"

# Default env location (/opt/conda/envs) is wiped on restart.
conda config --add envs_dirs "$HOME/envs"
eval "$(conda shell.bash hook)"
[ -d "$HOME/envs/vla-adapter" ] || conda create -y -q -p "$HOME/envs/vla-adapter" python=3.10.16
conda activate "$HOME/envs/vla-adapter"

C="-c $PROJECT_ROOT/scripts/constraints.txt"
pip install -q $C torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
pip install -q $C -e third_party/VLA-Adapter
# LIBERO's top-level package has no __init__.py, so a PEP 660 editable install maps nothing.
pip install -q $C -e third_party/LIBERO --config-settings editable_mode=compat
pip install -q $C -r third_party/VLA-Adapter/experiments/robot/libero/libero_requirements.txt
# msgpack and msgpack-numpy are imported by experiments/robot/robot_utils.py but not declared upstream.
# imagecorruptions imports pkg_resources, which setuptools 82 removed.
pip install -q $C imagecorruptions ipykernel msgpack msgpack-numpy "setuptools<82"
python -c "import numpy, torch; assert numpy.__version__ < '2', numpy.__version__; assert torch.cuda.is_available()"

# Separate LIBERO config per env; LIBERO-Plus installs the same package name.
conda env config vars set LIBERO_CONFIG_PATH="$HOME/.libero-standard" -p "$HOME/envs/vla-adapter"
conda activate "$HOME/envs/vla-adapter"
echo N | python -c "import libero.libero"   # first import prompts for paths; accept defaults

for suite in Spatial-Pro Long-Pro; do
  hf download "VLA-Adapter/LIBERO-$suite" --local-dir "checkpoints/vla-adapter/LIBERO-$suite"
done
