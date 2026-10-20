# CS-652-Final-Project

My final project for CS 652 Deep Learning: reproduce [StableVLA](https://arxiv.org/abs/2605.18287) and make its per-frame Information Bottleneck gate temporal, then test robustness to visual corruption on LIBERO. The research plan and schedule are in [project_plan.md](project_plan.md); results per step are in [findings.md](findings.md).

## Repository layout

| Path | Contents |
|---|---|
| `stablevla/` | StableVLA code, vendored from [HumanNet@68eb86d](https://github.com/DAGroup-PKU/HumanNet/tree/main/src/model/StableVLA) (MIT). Runs both StableVLA and the VLA-Adapter Pro baseline. |
| `scripts/` | Environment setup, smoke tests, and the parallel eval runner |
| `results/eval/` | Per-episode eval results (CSV) and `summary.csv` (tracked) |
| `third_party/` | LIBERO clone (gitignored, created by the install script) |
| `checkpoints/`, `logs/` | Model weights and eval logs (gitignored) |

## Setup from scratch

These steps target SDSU's VERNE JupyterHub (Ubuntu container, A100 MIG slice, only `/home/jovyan` persists). Any Linux machine with an NVIDIA GPU, conda, and sudo should work the same way. Expect ~20 GB of disk and ~30–45 minutes.

### 1. Start a server

In JupyterHub, request a GPU, at least 8 CPU cores (more if you get more GPUs: ~2 cores per eval job), and at least 32 GB RAM. The PyTorch or Reinforcement Learning image works; the scripts create their own Python environment. Open a terminal in JupyterLab.

### 2. Clone the repo and configure the shell

The scripts assume the repo lives at `~/CS-652-Final-Project`.

```bash
cd ~
git clone https://github.com/adamlizerbram/CS-652-Final-Project.git
cd CS-652-Final-Project

# Optional: tokens for GitHub pushes / Hugging Face (see .env.example). .env is gitignored.
cp .env.example .env && chmod 600 .env

# Load project settings (rendering backend, cache paths, .env) in every new terminal.
echo '[ -f ~/CS-652-Final-Project/scripts/env.sh ] && source ~/CS-652-Final-Project/scripts/env.sh' >> ~/.bashrc
conda init bash
source ~/.bashrc
```

To push from the cluster with the token in `.env`, without storing it anywhere else:

```bash
git config credential.helper '!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f'
```

### 3. Install system packages (after every container start)

Packages installed with `apt` are wiped when the container restarts, so rerun this each time you start the server:

```bash
bash scripts/session_setup.sh
```

### 4. Create the environment and download weights (once)

Run this inside `tmux` (`tmux new -s install`) so a dropped browser connection doesn't stop it:

```bash
bash scripts/install_stablevla.sh
```

This creates the conda env at `~/envs/stablevla` with the StableVLA authors' exact package versions ([scripts/constraints-stablevla.txt](scripts/constraints-stablevla.txt)), clones LIBERO into `third_party/`, and downloads the Spatial and Long checkpoints for StableVLA and VLA-Adapter Pro into `checkpoints/`. It is safe to rerun.

Activate the environment for interactive work with `conda activate stablevla`. To use it in notebooks, register it as a kernel once:

```bash
conda activate stablevla
python -m ipykernel install --user --name stablevla --display-name "Python (stablevla)"
```

### 5. Smoke test

Each run is 10 LIBERO-Spatial episodes (~7 minutes); all three should report 10/10 successes.

```bash
bash scripts/smoke_test_stablevla.sh                     # StableVLA, clean
bash scripts/smoke_test_stablevla.sh impulse_noise 3     # StableVLA, corrupted
CKPT=~/CS-652-Final-Project/checkpoints/vla-adapter/LIBERO-Spatial-Pro bash scripts/smoke_test_stablevla.sh
```

## Running evaluations

[scripts/run_evals.py](scripts/run_evals.py) runs every model × suite × condition combination as parallel processes, pinned to the available GPU or MIG slices (2 jobs per 10 GB slice by default). Run it inside `tmux` with the env active:

```bash
conda activate stablevla && cd ~/CS-652-Final-Project

# Reproduction (Steps 1–2): both models, both suites, clean, 50 episodes per task
python scripts/run_evals.py --conditions clean --trials 50

# Corruption sweep (Step 4): defaults to clean + 4 corruptions x severities {3, 5}, 20 episodes per task
python scripts/run_evals.py

# Progress: pass the same options plus --status
python scripts/run_evals.py --conditions clean --trials 50 --status
```

Finished jobs are skipped on rerun, so after a crash or server restart just run the same command again. Results land in `results/eval/<job>.csv` (one row per episode) and `results/eval/summary.csv`. Use `--dry-run` to print the commands, `--help` for all options.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA error: out of memory` when jobs start | Each job needs ~4.2 GB of GPU memory. Check `nvidia-smi -L` and lower `--jobs-per-device`. |
| A job fails with `exit -9` | Killed for exceeding the container's RAM (~4.5 GB per job). Lower `--max-jobs`; on a 16 GB / 8-core server use `--max-jobs 3`. |
| EGL / OpenGL errors when creating the environment | Rerun `scripts/session_setup.sh` (apt packages are lost on restart). If EGL still fails, set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` in `.env`. |
| `conda activate` says to run `conda init` | `conda init bash && source ~/.bashrc` |
| Jobs stop overnight | The server may have been shut down for inactivity. Keep a JupyterLab tab open, then rerun the same `run_evals.py` command to resume. |
| Package import errors after changing versions | The pins and the reason for each are commented in `scripts/constraints-stablevla.txt` and `scripts/install_stablevla.sh`. |
