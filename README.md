# Impulse Noise Robustness in StableVLA

CS 652 Deep Learning final project. [StableVLA](https://arxiv.org/abs/2605.18287) adds an Information Bottleneck (IB) gate to VLA-Adapter Pro and is far more robust to visual corruption on LIBERO. We test where that robustness comes from with training-free interventions at the gate, the projector and the input pixels.

## Key results

Severity-5 corruption, 200 paired episodes per configuration, exact McNemar tests.

- **The IB gate is not the source of robustness at inference.** Smoothing the gate, fixing it to its clean mean or removing the IB branch leaves success unchanged (impulse noise on Spatial: 78.0, 78.5, 82.5 vs. 80.5%).
- **A 3×3 spatial median on the input closes the impulse-noise gap.** StableVLA goes from 80.5 to 98.5% on Spatial and from 33.0 to 93.5% on Long, with no detectable clean cost.
- **The same filter gives VLA-Adapter Pro StableVLA's advantage.** VLA-Adapter Pro goes from 36.5 to 96.5%, close to StableVLA with the filter (98.5%, p = 0.34).
- **Temporal averaging pays for motion lag.** Every multi-frame pixel window costs success as its span grows. Averaging projector features over model calls collapses the policy (5.5%).
- **The fix is specific to impulse noise.** Neither the median nor a Gaussian blur helps against Gaussian noise or defocus blur.

[analysis.md](analysis.md) has the cross-run tables behind these numbers.

## Example videos

[videos/](videos/) has rollouts of the same episode under different conditions. File names are `<suite>_t<task>e<episode>_<n>_<condition>[_<filter>]_<outcome>.mp4`; `pro_` marks VLA-Adapter Pro, all others are StableVLA.

| Episode | Shows |
|---|---|
| `spatial_t9e2_*` | Clean success, impulse-noise failure, temporal median still fails, spatial median succeeds |
| `long_t0e1_*` | The same on a long-horizon task: impulse noise fails, spatial median succeeds |
| `pro_spatial_t0e0_*` | VLA-Adapter Pro fails under impulse noise and succeeds with the spatial median |
| `spatial_t5e1_*` | Defocus blur fails with and without the spatial median |

## Repository layout

| Path | Contents |
|---|---|
| `stablevla/` | StableVLA code, vendored from [HumanNet@68eb86d](https://github.com/DAGroup-PKU/HumanNet/tree/main/src/model/StableVLA) (MIT), with our interventions added to [run_libero_eval_noise.py](stablevla/experiments/robot/libero/run_libero_eval_noise.py). Runs both StableVLA and the VLA-Adapter Pro baseline. |
| `scripts/` | Environment setup, smoke tests, the parallel eval runner, analysis and figure scripts |
| `results/eval/` | Per-episode eval results (one CSV per run) and `summary.csv` |
| `results/comparisons/` | Paired comparisons (McNemar, lag, gate statistics) from [scripts/compare_runs.py](scripts/compare_runs.py) |
| `results/` (other) | Gate error split, fixed gate, stage distortion probe and checkpoint weight comparisons |
| `figures/` | Figures from [scripts/make_figures.py](scripts/make_figures.py) |
| `videos/` | Example rollouts |
| `third_party/` | LIBERO clone (gitignored, created by the install script) |
| `checkpoints/`, `logs/` | Model weights and eval logs (gitignored) |

## Setup

Requires Linux with an NVIDIA GPU (~4.2 GB memory per eval job), conda and sudo; the install checks for CUDA ([scripts/install_stablevla.sh](scripts/install_stablevla.sh)), so macOS is not supported. Windows should work through WSL2 with an NVIDIA GPU but is untested. Expect ~20 GB of disk and ~30–45 minutes.

### 1. Clone and configure the shell

```bash
git clone https://github.com/adamlizerbram/CS-652-Final-Project.git
cd CS-652-Final-Project

# Optional: Hugging Face token (see .env.example). .env is gitignored.
cp .env.example .env && chmod 600 .env

# Load project settings (rendering backend, cache paths, .env) in every new shell.
echo "source $PWD/scripts/env.sh" >> ~/.bashrc
conda init bash
source ~/.bashrc
```

### 2. Install system packages

MuJoCo renders headless through EGL. On Debian/Ubuntu:

```bash
bash scripts/session_setup.sh
```

### 3. Create the environment and download weights

```bash
bash scripts/install_stablevla.sh
```

This creates the conda env at `~/envs/stablevla` with the StableVLA authors' exact package versions ([scripts/constraints-stablevla.txt](scripts/constraints-stablevla.txt)), clones LIBERO into `third_party/`, and downloads the Spatial and Long checkpoints for StableVLA and VLA-Adapter Pro into `checkpoints/`. It is safe to rerun.

### 4. Smoke test

Each run is 10 LIBERO-Spatial episodes (~7 minutes on an A100 slice); all three should report 10/10 successes.

```bash
bash scripts/smoke_test_stablevla.sh                     # StableVLA, clean
bash scripts/smoke_test_stablevla.sh impulse_noise 3     # StableVLA, corrupted
CKPT=$PWD/checkpoints/vla-adapter/LIBERO-Spatial-Pro bash scripts/smoke_test_stablevla.sh
```

## Running evaluations

[scripts/run_evals.py](scripts/run_evals.py) runs every model × suite × condition combination as parallel processes, pinned to the available GPUs or MIG slices (2 jobs per device by default). Run it from the repo root with the env active, inside `tmux` for long sweeps:

```bash
conda activate stablevla

# Reproduction: both models, both suites, clean, 50 episodes per task
python scripts/run_evals.py --conditions clean --trials 50

# Corruption sweep: defaults to clean + 4 corruptions x severities {3, 5}, 20 episodes per task
python scripts/run_evals.py

# Progress: pass the same options plus --status
python scripts/run_evals.py --conditions clean --trials 50 --status
```

Finished jobs are skipped on rerun, so after a crash or restart just run the same command again. Results land in `results/eval/<job>.csv` (one row per episode) and `results/eval/summary.csv`. Use `--dry-run` to print the commands, `--help` for all options.

### Interventions

Each intervention is a `--variant TAG "FLAGS"` pair; the tag becomes the run's file suffix.

| Tag | Flags | Intervention |
|---|---|---|
| `gema-k4` | `--gate_ema_k 4` | EMA of the IB gate over model calls |
| `gate-fixed` | `--gate_fixed $PWD/results/fixed_gates/stablevla_spatial_clean_n20.npz` | Gate replaced by its clean mean ([scripts/mean_gate.py](scripts/mean_gate.py)) |
| `ib-off` | `--ib_off True` | IB branch removed |
| `fema-k4` | `--feature_ema_k 4` | EMA of the projector output over model calls |
| `pix-k2`, `pix-k4` | `--pixel_smooth_k 2` (or `4`) | Per-pixel mean of the last k frames |
| `pix-k4-s8` | `--pixel_smooth_k 4 --pixel_smooth_stride 8` | Mean of the frames at the last 4 model calls |
| `pix-med3` | `--pixel_smooth_k 3 --pixel_smooth_mode median` | Per-pixel median of the last 3 frames |
| `pix-smed3` | `--pixel_spatial_median 3` | 3×3 spatial median of the current frame |
| `pix-gblur2` | `--pixel_gaussian_blur 2` | Gaussian blur, σ = 2 pixels |

Add `--gate_save_full_episodes 200` to save every episode's gates for the first-call gate error E0 ([scripts/gate_premise.py](scripts/gate_premise.py)). For example, the spatial median on both models under impulse noise:

```bash
python scripts/run_evals.py --suites spatial --conditions clean impulse_noise-s5 --variant pix-smed3 "--pixel_spatial_median 3"
```

### Analysis and figures

```bash
python scripts/compare_runs.py BASE VARIANT        # paired McNemar test, lag and gate stats for two runs
python scripts/make_figures.py                     # regenerate figures/ from results/
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA error: out of memory` when jobs start | Each job needs ~4.2 GB of GPU memory. Check `nvidia-smi -L` and lower `--jobs-per-device`. |
| A job fails with `exit -9` | Killed for exceeding RAM (~4.5 GB per job). Lower `--max-jobs`; with 16 GB RAM use `--max-jobs 3`. |
| EGL / OpenGL errors when creating the environment | Rerun `scripts/session_setup.sh`. If EGL still fails, set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` in `.env`. |
| `conda activate` says to run `conda init` | `conda init bash && source ~/.bashrc` |
| `AssertionError` on `torch.cuda.is_available()` during install | No usable NVIDIA GPU or driver; check `nvidia-smi`. The torch 2.2.0 wheels need a driver that supports CUDA 12.1. |
| Package import errors after changing versions | The pins and the reason for each are commented in `scripts/constraints-stablevla.txt` and `scripts/install_stablevla.sh`. |
