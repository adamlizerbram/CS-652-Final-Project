# Source from ~/.bashrc on VERNE. Only /home/jovyan persists across container restarts.
export PROJECT_ROOT="$HOME/CS-652-Final-Project"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# Caches go to /tmp so they don't eat the 80 GB home quota.
export PIP_CACHE_DIR=/tmp/pip-cache
export CONDA_PKGS_DIRS=/tmp/conda-pkgs
export HF_HOME=/tmp/hf-home

# Secrets (GITHUB_TOKEN, HF_TOKEN) live in the gitignored .env.
if [ -f "$PROJECT_ROOT/.env" ]; then
  set -a; source "$PROJECT_ROOT/.env"; set +a
fi
