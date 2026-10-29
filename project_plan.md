# Execution Guide: Temporal Information Bottlenecks for Robust VLA Models

Context file for continuing work in new chat sessions. Class project (~5 weeks, started early Oct 2026): reproduce StableVLA, then make its per-frame Information Bottleneck (IB) gate temporal and test robustness to visual corruption, especially on long-horizon tasks.

This file is the plan: scope, steps, commands, implementation notes. Results and findings per step are in [findings.md](findings.md).

**Scope (updated 2026-10-13):** StableVLA + VLA-Adapter **Pro** on LIBERO-Spatial and LIBERO-Long; impulse_noise (resampled per frame) and defocus_blur (fixed given the image) at severity 5. Cut for compute (see Compute budget and Step 4): severity 3, jpeg_compression, gaussian_noise beyond one smed3 check (Step 7, extra runs), LIBERO-Plus zero-shot, TTF-VLA runs (Step 8; compared from its published results instead), and variant (ii) (Step 9); all are future work. Variant (i) gate averaging was the planned core deliverable, but Step 5 showed the gate has almost no frame-to-frame flicker to remove, so the core question is now *where* temporal averaging must happen (before vs. after the encoder), with pixel-space smoothing (Step 7) as the main experiment.

Items marked **[verify]** are inferred from papers, not from reading the code. Check them in the repo before relying on them. Items marked **[resolved]** were checked against the code.

**Status (2026-10-29):** Steps 0–7 done, all runs finished; Step 10 analysis in [analysis.md](analysis.md); Step 11 (figures, write-up) next. Headline: temporal context doesn't help; neither the adaptive gate nor StableVLA's training does robustness work that a training-free 3×3 spatial median doesn't do on impulse noise; nothing tested fixes gaussian noise or defocus (findings.md summary). Setup lives in `scripts/` (see `env.sh`, `install_stablevla.sh`); StableVLA is vendored at `stablevla/` (HumanNet@68eb86d, MIT, minus `figure/`), so all model edits are diffs against that first commit. Compute: SDSU VERNE JupyterHub, max container = 4 × MIG 1g.10gb A100 slices (≈10 GB, 1/7 of the SMs each), 8 CPUs, 16 GB RAM. Each eval job needs ≈4.2 GB GPU and ≈4 GB RAM, so **RAM caps it at 3 parallel jobs** (4 jobs hit the 16 GB limit). Only `/home/jovyan` persists.

---

## Step overview and schedule

| Step | Task | Week | Required? |
|---|---|---|---|
| 0 | Environment + feasibility checks | Days 1–2 | Yes |
| 1 | Reproduce VLA-Adapter | 1 | Yes |
| 2 | Reproduce StableVLA | 1 | Yes (fallback exists) |
| 3 | Corruption pipeline | 1 | Yes |
| 4 | Baseline evaluation (LIBERO, severity 5) | 2 | Yes |
| 5 | Gate instrumentation | 2 | Yes |
| 6 | Variant (i): gate averaging | 3 | Yes, confirmatory test (predicted null) |
| 7 | Where to average: pixel vs. feature vs. gate | 3 | Yes, core result |
| 8 | TTF-VLA comparison (cited results, no runs) | 4 | Yes (write-up) |
| 9 | Variant (ii): windowed Gram matrix | — | Cut (future work) |
| 10 | Analysis | 4–5 | Yes |
| 11 | Figures + write-up | 5 | Yes |

Milestones: complete reportable result (Steps 0–7) by end of week 3. No new experiments in week 5.

### Compute budget (2026-10-13)

Estimated job-hours per 200-episode job with 3 jobs in parallel, scaled from the clean runs by the paper's s5 success rates (failed episodes run to the step limit, 220 Spatial / 520 Long): Spatial clean ≈ 2.7, Spatial s5 ≈ 3.2–3.5, Long clean ≈ 6.2, Long s5 ≈ 10–11. Wall time ≈ job-hours / 3, but never less than the longest job.

| Step | As originally planned | Lean (adopted) | Job-h |
|---|---|---|---|
| 4 | 2 models × 2 suites × (clean + 4 corruptions × s3, s5) | 6 jobs (see Step 4) | ≈ 34 |
| 6 | Spatial: gaussian, impulse, clean | Spatial: impulse + clean, k = 4 | ≈ 6 |
| 7 | k ∈ {2, 4}, Spatial and Long, all configs | Staged: Spatial picks the config, Long runs only the winner (see Step 7) | ≈ 37 |
| 8 | TTF-VLA port + runs (≈ 35 job-h) | Cut | 0 |
| 9 | Training | Cut | 0 |
| **Total** | **≈ 280 job-h ≈ 95 h wall** | | **≈ 77 job-h ≈ 30 h wall** |

The full plan would fit ~2.5 weeks of nonstop running, but the lean plan leaves slack for server restarts, idle shutdowns, reruns after bugs, and Step 7's Spatial → Long dependency. Why each cut is safe:
- **Clean:** the n50 clean runs are deterministic, so their episodes 0–19 per task are the paired n20 clean baseline for both models.
- **gaussian_noise:** behaves like impulse_noise at the gate (Step 5: E0 2.66 vs. 2.75e-2, removable 8% vs. 9%).
- **jpeg_compression:** one fixed corruption (defocus_blur) is enough for the resampled-vs-fixed mechanism test, which also doesn't need the long horizon, so defocus runs on Spatial only.
- **TTF-VLA, variant (ii):** neither is needed to answer where to average; Step 5 shows (ii) has little headroom.

Throughput lever: RAM is the only cap at 3 jobs (GPU slices and CPUs fit 4). Cutting per-job RAM below ≈ 3.3 GB would add ~33% throughput to every remaining step.

---

## Step 0 — Environment and feasibility checks (days 1–2)

Do these first; they determine whether the plan is viable.

1. **GPU access.** Confirm GPU type, memory, and hours available. VLA-Adapter reports ~8 hours training per suite on one consumer GPU. Evaluation rollouts will cost more than training.
2. **Clone VLA-Adapter** (`OpenHelix-Team/VLA-Adapter`). Follow its README to install LIBERO (MuJoCo/robosuite). Run one evaluation episode with a released LIBERO checkpoint. Most setup time is lost here (simulator versions, rendering backend like EGL/OSMesa for headless servers).
3. **Get StableVLA.** Code: `DAGroup-PKU/HumanNet/tree/main/src/model/StableVLA`. Weights: HuggingFace `DAGroup-PKU/StableVLA`. Confirm the checkpoint loads and produces actions.
   - If it works: skip the vision-language alignment stage entirely by warm-starting from these weights.
   - If it doesn't: fallback is to port the IB-Adapter (~60 lines, see Technical Reference) into VLA-Adapter yourself and compare against StableVLA's published numbers.
4. **Install LIBERO-Plus** (`sylvestf/LIBERO-plus`). **Cut (2026-10-13):** out of scope for compute; not installed. It is a drop-in replacement (`pip install -e .`), so install it in a separate environment or confirm it doesn't break standard LIBERO.
5. `pip install imagecorruptions` for the corruption pipeline.

**Check while exploring the code [resolved]:**
- Policy query rate: `NUM_ACTIONS_CHUNK = 8`, executed open-loop, so the model is called once per 8 env steps. k = 4 model calls ≈ 32 env steps.
- Cameras: each image goes through the vision backbone separately, then patches are concatenated (2 × 256 = 512 tokens) **before** a single projector call (`modeling_prismatic.py:220-237, 576`). One gate per head per call covers both views.
- Projector: `PrismaticProjector` in `stablevla/prismatic/extern/hf/modeling_prismatic.py`, branch chosen by the checkpoint's `arch_specifier` (`fusedfan-projector` = StableVLA, `fused-gelu-mlp` = VLA-Adapter). The gate is computed in `EfficientChannelAttention.forward` (`stablevla/prismatic/util/nn_utils.py:83`); its formula differs from the paper (see Technical reference).

**Findings:** see findings.md Step 0 (the baseline is VLA-Adapter **Pro**; one codebase and env serve both models; eval is deterministic).

---

## Step 1 — Reproduce VLA-Adapter (week 1)

**Goal:** confirm the pipeline works end to end before touching StableVLA.

1. Evaluate the released VLA-Adapter **Pro** checkpoint on LIBERO-Spatial clean. Target 99.6% (VLA-Adapter README; original checkpoint: 97.8).
2. If time permits, also run LIBERO-Long clean (README: Pro 96.4; StableVLA's paper reports VLA-Adapter at 94.4, version unstated).
3. Record per-task success, not just the suite average.

If the released checkpoint reproduces, you don't need to retrain VLA-Adapter.

**Result:** reproduces on both suites (findings.md Step 1).

---

## Step 2 — Reproduce StableVLA (week 1)

**Goal:** match published numbers on LIBERO-Spatial.

Targets (from the paper):
- Spatial clean ~96.2; severity 3 / 4 / 5 ~94.3 / 92.1 / 82.0 (averages over all corruptions)
- Long clean 93.6 (VLA-Adapter 94.4); Long severity 5: 45.3 (VLA-Adapter 26.2), also averaged
- Per-corruption s5 (appendix): impulse_noise Spatial 80.8 / Long 30.2 (VLA-Adapter Pro 38.0 / 2.6), defocus_blur Spatial 65.0

Published fine-tuning config, needed if you retrain: LoRA rank 64, LR 2e-4, batch 64–128 depending on suite, λ = 0.3, stochastic pathway dropout p_drop 0.0–0.4 per suite (≈0 on Long).

**Go/no-go at end of week 1:** if StableVLA inference does not run, switch to the fallback in Step 0.3. Write the decision down. **Decision (2026-10-11): go** (findings.md Step 2).

Note: StableVLA evaluates 50 episodes per task, 500 per suite. TTF-VLA uses 20 per task, 200 per suite.

**Result:** reproduces on both suites; worse than VLA-Adapter Pro on clean Long (findings.md Step 2).

---

## Step 3 — Corruption pipeline (week 1)

StableVLA's "ImageNet-C" protocol means applying ImageNet-C corruption functions to LIBERO's rendered camera frames at evaluation time. It is not an ImageNet dataset.

```python
from imagecorruptions import corrupt, get_corruption_names

def corrupt_obs(img_uint8_hwc, name, severity):
    # img: numpy uint8, H x W x 3
    return corrupt(img_uint8_hwc, corruption_name=name, severity=severity)
```

Insert this between the simulator's observation and the policy's preprocessing in the evaluation loop.

**Choose corruption types deliberately.** Some corruptions are stochastic (resampled each call: gaussian_noise, shot_noise, impulse_noise) and some are deterministic given the image (gaussian_blur, defocus_blur, jpeg_compression, contrast; fog is NOT, see below). Temporal averaging can only cancel noise that changes frame to frame. Prediction: temporal methods help much more on stochastic corruptions than deterministic ones. Pick at least two of each, e.g.:

| Family | Type | Per-frame behavior |
|---|---|---|
| Noise | gaussian_noise | stochastic |
| Noise | impulse_noise | stochastic |
| Blur | defocus_blur | deterministic |
| Digital | jpeg_compression | deterministic |

Severities 3 and 5 originally; severity 5 only since 2026-10-13 (see Step 4). Glass blur is very slow; StableVLA dropped it outside Spatial.

**[resolved] Measured per-call behavior:** see findings.md Step 3. Fog turned out to be resampled, so it was replaced by jpeg_compression to keep two of each kind (2026-10-13: cut to one of each, impulse_noise and defocus_blur; see Compute budget). `scripts/corruption_gallery.py FRAME` renders the figure (clean, s3, s5, a second s5 call, and their difference) for the write-up.

**[resolved]** StableVLA ships this pipeline: `stablevla/experiments/robot/libero/run_libero_eval_noise.py` (`--corruption_type`, `--corruption_severity`; severity 0 = clean). It corrupts **both** third-person and wrist images with `imagecorruptions`, before resizing. Our only edits: `--save_rollout_videos False` and an `EPISODE_RESULT` log line per episode. Since one gate covers both cameras, a corrupted wrist view also perturbs the gating of the third-person view.

---

## Step 4 — Baseline evaluation (week 2)

Lean set (2026-10-13), 20 episodes per task, severity 5:

| Model | Spatial | Long | Purpose |
|---|---|---|---|
| StableVLA | clean, impulse_noise, defocus_blur | impulse_noise | Baseline for Steps 6–7; clean n20 is the full-gate reference for E0 |
| VLA-Adapter Pro | impulse_noise | impulse_noise | Reproduces the paper's claim that StableVLA is more robust under corruption |

Clean baselines otherwise come from the n50 runs (episodes 0–19); confirmed: StableVLA Spatial clean n20 matches n50 episodes 0–19 on success and steps in 200/200 episodes. Original plan: both models × both suites × clean + 4 corruptions × severities {3, 5}, plus LIBERO-Plus. Why each condition was cut is in Compute budget above.

**Scope cuts (2026-10-13), for compute:**
- **Severity 3 dropped.** Severity 5 is where the paper's effects are largest, where Step 5 measured the gate, and where Steps 6–7 run, so the core comparisons are intact. Lost: the severity curve and the paper's Spatial s3 target (94.3).
- **LIBERO-Plus dropped** (originally: zero-shot on the camera-viewpoint and sensor-noise dimensions). It needs a separate install and runner support, and the reframed question (where to average, Step 7) doesn't depend on it. Report as future work.
- At 200 episodes per suite the 95% CI near p = 0.5 is ±7 points; paired McNemar tests (Step 10) recover most of that power.

**Command** (each runner keeps up to 3 jobs running; `long` is listed first so the ≈ 11 h Long jobs start first):

```bash
python scripts/run_evals.py --suites long spatial --conditions impulse_noise-s5 -- --gate_save_full_episodes 200; \
python scripts/run_evals.py --models stablevla --suites spatial --conditions clean defocus_blur-s5 -- --gate_save_full_episodes 200
```

6 jobs, ≈ 34 job-h, ≈ 14 h wall (≈ 11 h for the first command, ≈ 3.5 h for the second). `--gate_save_full_episodes 200` saves full gates for every StableVLA episode (≈ 2 GB; no-op for VLA-Adapter), so `scripts/gate_premise.py` can measure E0 on all 10 Spatial tasks instead of the 2 episodes behind the Step 5 table (Long has no clean n20 job, so no E0 there).

**Budget evaluation compute.** Rollout count = suites × conditions × episodes; see Compute budget above. Long episodes can run several hundred env steps. Recommendations:
- Use 20 episodes per task (200 per suite) for sweeps and exploratory runs; use the full 50 per task only for final configurations.
- Run environments in parallel processes if memory allows.
- Log results per episode to disk as they finish so a crash doesn't lose progress.
- Script runs to go unattended; start long jobs overnight.

Draft the full results table now with empty cells and fill it in as numbers arrive.

**Result:** findings.md Step 4. `scripts/compare_runs.py BASE VARIANT` prints the paired tests.

**Runner:** `scripts/run_evals.py` (in the stablevla env, in tmux) runs model × suite × condition jobs as parallel processes on the one GPU, skips finished jobs on rerun, and writes per-episode CSVs to `results/eval/` plus `results/eval/summary.csv`. At ~35 s/episode (Spatial) and an estimated ~70 s (Long), one model at 20 episodes/task is ~17 h (Spatial) + ~35 h (Long) sequentially; with 3 parallel jobs (≈8 min per 10 Spatial episodes each, vs ≈7 min alone), Steps 1–2 (clean, 50/task, both models and suites) take ≈11 h. (The original severity {3, 5} sweep was estimated at ≈40 h before accounting for failed corrupted episodes running to the step limit.) Cutting per-job RAM below ≈3.3 GB would allow a 4th job.

---

## Step 5 — Gate instrumentation (week 2)

**Goal:** check the premise before building anything. If StableVLA's gate is already temporally stable under corruption, temporal smoothing has nothing to fix.

Log the gate `A_h` (one d × d matrix per head per model call) during clean and corrupted rollouts. Compute per episode:

**Temporal gate variation** (how much the gate flickers between consecutive calls):

  V = (1 / (H·(T−1))) Σ_h Σ_{t=2..T} ‖A_{h,t} − A_{h,t−1}‖_F² / d²

**Mean gate openness** (how much is passed through):

  O = mean over h, t, and all entries of σ(G_{h,t}/√d)

Measure O on the sigmoid output **before** the per-head temperature multiply, so it stays in [0, 1] and is comparable across heads. Sizes: H = 16 heads, d = 896/16 = 56 channels per head, N = 512 tokens (both cameras), one gate per model call.

What to look for:
- V higher under stochastic corruption than clean → temporal smoothing has signal to remove. Premise supported.
- V similar between clean and corrupted → premise weak. Pivot the framing to a measurement result explaining why.
- O lower under corruption → gate is closing on noise as designed.

Storing full gates is large (H × d² floats per call). Store V and O online, plus full gates for a handful of episodes for visualization.

**Implemented:** `EfficientChannelAttention` has a `gate_hook` applied to σ(G) before the τ multiply (identity when unset; verified bitwise-identical outputs). `stablevla/prismatic/util/temporal_gate.py` has `GateRecorder`, which `run_libero_eval_noise.py` attaches by default (`--gate_stats`, no-op for VLA-Adapter). Outputs per job in `logs/eval/<job>/gates/`: `gate_calls.jsonl` (per-call, per-head O and V for every episode) and `gates_task*_ep*.npz` (full σ(G) for the first `--gate_save_full_episodes` episodes). Per-episode O and V also land in the `gate_*` columns of `results/eval/<job>.csv`, so every Step 4 run measures the premise for free. The Step 6 EMA plugs into the same hook.

**Findings:** premise weak; ≈ 90% of the gate's corruption error is a fixed shift, not flicker (findings.md Step 5, including the wobble / E0 estimators). `scripts/gate_premise.py` writes `results/gate_premise_results.txt`.

**Decision (2026-10-13):** this is the "V similar → pivot" case above, with a mechanism. Step 5 becomes a headline result (the gate's corruption error is ~90% shift, which explains why gate smoothing can't help). Step 6 shrinks to a confirmatory test of that prediction. Step 7's pixel-space smoothing becomes the main experiment, testing *where* to average.

---

## Step 6 — Variant (i): gate averaging (week 3, confirmatory test)

**Reframed (2026-10-13):** Step 5 bounds the gate-error reduction at ≈ 7–8% (k = 4–8), so the prediction is no measurable success-rate gain. Run once: EMA k = 4 on Spatial with impulse_noise-s5 and clean (regression check; baseline = n50 episodes 0–19), compared to the Step 4 baseline with paired McNemar tests. A null confirms the Step 5 mechanism. Run the full k sweep below only if it unexpectedly helps.

**Idea:** smooth the gate over time **after** the sigmoid. Inference-only: no new parameters, no retraining, no dataloader change.

Single-frame gate (StableVLA, as implemented): A_{h,t} = τ_h · σ(G_{h,t} / √d). τ_h is a constant per head, so smoothing σ(·) and smoothing A are equivalent.

**Exponential moving average version:**

  Ā_{h,t} = α · Ā_{h,t−1} + (1 − α) · A_{h,t},  with Ā_{h,0} = A_{h,0}

Map window size k to α with the standard EMA span relation α = 1 − 2/(k+1) (k=2 → α≈0.33, k=4 → 0.6, k=8 → 0.78).

**Sliding-window version (alternative):** Ā_{h,t} = (1/k) Σ_{i=0}^{k−1} A_{h,t−i}, using fewer frames at the start of an episode.

Then use Ā_{h,t} in place of A_{h,t}: Z_h = V_h · Ā_{h,t}.

Implementation sketch (wrap the IB-Adapter's gate computation):

```python
class TemporalGateEMA:
    def __init__(self, alpha):
        self.alpha = alpha
        self.state = {}          # one gate per call (cameras share it); key -> (B, H, d, d) tensor

    def reset(self):             # CALL AT EVERY EPISODE START
        self.state = {}

    def __call__(self, key, A):  # A: gate tensor for this call
        prev = self.state.get(key)
        A_bar = A if prev is None else self.alpha * prev + (1 - self.alpha) * A
        self.state[key] = A_bar.detach()
        return A_bar
```

Hook it into `EfficientChannelAttention.forward` (`stablevla/prismatic/util/nn_utils.py:83`) right after `attn = torch.sigmoid(attn_logits) * self.temperature` and before `x_out = attn @ v_t`. Both cameras share one gate per call, so a single state per episode suffices.

**Experiments (original plan, superseded by the reframe above):** k ∈ {2, 4, 8} (EMA and/or sliding window) on Spatial and Long, clean + corrupted. TTF-VLA's keyframe sweep found its best interval at K=3 and degradation beyond ~15–20, which supports small windows.

**Implemented (2026-10-18):** `TemporalEMA` in `stablevla/prismatic/util/temporal_smoothing.py` (float32 state; first call passes through), enabled by `--gate_ema_k K` in `run_libero_eval_noise.py` (0 = off; errors on models without an IB gate) and reset with the recorder at every episode start. It is chained before `GateRecorder`, so a run's gate V/O describe the smoothed gate the model uses. Checked on synthetic gates: k = 4 cuts iid variance to 0.248 (expected 0.25). Run:

```bash
python scripts/run_evals.py --models stablevla --suites spatial --conditions impulse_noise-s5 clean --tag gema-k4 -- --gate_ema_k 4
python scripts/compare_runs.py stablevla_spatial_impulse_noise-s5_n20 stablevla_spatial_impulse_noise-s5_n20_gema-k4 stablevla_spatial_clean_n20 stablevla_spatial_clean_n20_gema-k4
```

**Critical:** reset state at every episode boundary. A missed reset leaks the previous episode's gate into the next and looks like method failure.

**Result (2026-10-20): null, as predicted** (findings.md Step 6). The k sweep is skipped.

---

## Step 7 — Where to average: pixel vs. feature vs. gate (week 3, core result)

**Promoted (2026-10-13)** from controls to the main experiment. Step 5 found that per-frame noise is mostly converted into a fixed shift before it reaches the gate. Pixel smoothing averages before the encoder, where resampled noise is still independent per frame, so it can shrink the shift itself (a k-frame mean cuts iid pixel-noise variance to 1/k), at the cost of motion blur (8 env steps between calls). Feature-space EMA sits after the encoder and likely shares the gate's problem. Predictions: pixel smoothing helps on impulse_noise but not on defocus_blur; feature and gate EMA help on neither; pixel smoothing may cost some clean success.

**Staged runs (StableVLA, 20/task, ≈ 37 job-h):**
1. **Spatial (≈ 21 job-h):** pixel k = 2, pixel k = 4, feature EMA k = 4, each on impulse_noise-s5 + clean; then defocus_blur-s5 for the best pixel config (the resampled-vs-fixed test). These can run alongside Step 6's two Spatial jobs.
2. **Long (≈ 16 job-h):** only the best Spatial config, on impulse_noise-s5 + clean, for the horizon comparison (Step 10 DiD).

**Implemented (2026-10-18)** in `stablevla/prismatic/util/temporal_smoothing.py`, flags in `run_libero_eval_noise.py`:
- `--pixel_smooth_k K --pixel_smooth_stride S`: `FrameWindow`, per-camera mean of the last K corrupted 256×256 frames taken S env steps apart, before resizing. Built per episode in `run_episode` and filled during the 10 settle steps, so the first call is already smoothed and `gate_premise.py`'s E0 measures how much pixel averaging shrinks the shift. S = 1 (main) blurs only K−1 steps of motion; S = 8 uses the frames at model calls, the same timing as gate/feature EMA, and is run once as a motion-blur ablation.
- `--pixel_smooth_mode median` (added 2026-10-20): per-pixel median over the same window instead of the mean, for impulse noise (see findings.md Step 7).
- `--pixel_spatial_median K` (added 2026-10-20): `SpatialMedian`, a per-frame K × K median per channel with no temporal window; the no-lag control for the temporal median. Exclusive with `--pixel_smooth_k`.
- `--feature_ema_k K`: `TemporalEMA` on `model.projector`'s output (512 tokens, before proprio is appended) via a forward hook, reset per episode.
- `gate_premise.py` pairs tagged runs that have no clean job of their own with the untagged clean baseline (the true clean gate). Once a tag has its own clean job (Round B: pix-k2, pix-k4), its E0 is measured against that smoothed clean gate instead, as for gema-k4.

**Round A** (decided 2026-10-18; impulse_noise-s5 only, clean deferred to configs that matter; 4 jobs ≈ 13 job-h): pixel k = 4 (`pix-k4`), pixel k = 2 (`pix-k2`), pixel k = 4 stride 8 (`pix-k4-s8`), feature k = 4 (`fema-k4`). Pixel jobs save full gates for every episode (`--gate_save_full_episodes 200`) for E0. **Result (2026-10-20):** no config helps; pix-k4 −11 points, feature EMA and stride 8 collapse (findings.md Step 7).

**Round B** (decided 2026-10-20; 4 jobs ≈ 13 job-h, ≈ 6–7 h wall), all with `--gate_save_full_episodes 200`:
- `pix-k2` clean: clean regression for the only harmless config.
- `pix-k4` clean: separates motion blur (clean drops too) from the mean's change to the noise (clean holds) as the cause of pix-k4's loss.
- `pix-k2` defocus_blur-s5: the resampled-vs-fixed test.
- `pix-med3` impulse_noise-s5 (`--pixel_smooth_k 3 --pixel_smooth_mode median`): tests whether the right filter for impulse noise helps where the mean didn't.

Feature EMA gets no clean run (it didn't help). **Result (2026-10-20):** pix-med3 +6 (p = 0.088), pix-k4 clean −7.5 (motion lag), pix-k2 clean and defocus null (findings.md Step 7). Median k = 5 dropped (more lag than pix-k4). Long on hold until Round C.

**Round C** (decided 2026-10-20; 5 jobs ≈ 15 job-h, ≈ 6 h wall):
- `gate-fixed` impulse_noise-s5 + clean: does StableVLA's robustness need a gate that adapts to each input? The paper never tests this (findings.md, paper section). σ(G) is replaced at every call by its mean over the clean Spatial run (`results/fixed_gates/stablevla_spatial_clean_n20.npz`, from `scripts/mean_gate.py`; `--gate_fixed` installs `FixedGate` before the recorder). The fixed gate is identical under clean and corrupted input, so it also removes 100% of the gate's corruption error: the ceiling for any gate-side temporal method. Clean runs alongside impulse because a drop on impulse is only readable next to clean: impulse ≈ 80 → robustness comes from training and weights, not per-input gating; impulse drops but clean holds → per-input selection matters; both drop → a constant gate breaks the model. Its gate stats are trivial (V = 0); ignore its E0.
- `pix-med3` clean: pix-med3's motion cost; with Round B's impulse run it splits the +6 into denoising gain and lag cost.
- `pix-smed3` impulse_noise-s5 + clean (`--pixel_spatial_median 3`): no-lag denoising control. Matches or beats pix-med3 → the gain is denoising, not temporal. Its clean run measures the cost of blurring fine detail, the counterpart of pix-med3's lag cost.

One runner: variants × conditions, and pix-med3 impulse is skipped because its results exist. Full gates only for the pixel variants (the fixed gate is constant). The eval runs from `stablevla/`, so `--gate_fixed` takes an absolute path:

```bash
python scripts/run_evals.py --models stablevla --suites spatial --conditions impulse_noise-s5 clean --max-jobs 3 \
  --variant gate-fixed "--gate_fixed $PWD/results/fixed_gates/stablevla_spatial_clean_n20.npz" \
  --variant pix-smed3 "--pixel_spatial_median 3 --gate_save_full_episodes 200" \
  --variant pix-med3 "--pixel_smooth_k 3 --pixel_smooth_mode median --gate_save_full_episodes 200"
```

Round B commands, for reference:

```bash
# Runner A: slices 0-1. Runner B: slice 2, started after A's first checkpoint load.
python scripts/run_evals.py --models stablevla --suites spatial --conditions clean defocus_blur-s5 \
  --variant pix-k2 "--pixel_smooth_k 2" --max-jobs 2 -- --gate_save_full_episodes 200
sleep 180 && python scripts/run_evals.py --models stablevla --suites spatial --conditions impulse_noise-s5 \
  --variant pix-med3 "--pixel_smooth_k 3 --pixel_smooth_mode median" --max-jobs 1 --device-offset 2 -- --gate_save_full_episodes 200 && \
python scripts/run_evals.py --models stablevla --suites spatial --conditions clean \
  --variant pix-k4 "--pixel_smooth_k 4" --max-jobs 1 --device-offset 2 -- --gate_save_full_episodes 200
```

**Extra runs** (decided 2026-10-27; 3 jobs ≈ 10 job-h): StableVLA Spatial gaussian_noise-s5 baseline + `pix-smed3`, and VLA-Adapter Pro + `pix-smed3` on Spatial impulse_noise-s5. **Result (2026-10-28):** smed3 null on gaussian; Pro + smed3 96.5, matching StableVLA + smed3 (findings.md Step 7).

Original framing: controls answer "is the gain from smoothing the *gate* specifically, or from any temporal smoothing?"

True frame stacking (feeding k frames of tokens to the LLM) changes the input length and needs retraining, so for an inference-only comparison use matched training-free controls:

1. **Pixel-space smoothing:** average the last k input images before encoding. Tests whether simple denoising of the input explains the gain.
2. **Feature-space smoothing:** EMA on the projector output Z instead of the gate A. Tests whether the gate is the right place to apply temporal context.

If gate averaging beats both, the gate is the right intervention point. If pixel smoothing matches it, the method reduces to input denoising, which is still a reportable finding.

If variant (ii) is trained, add retrained frame stacking as its control.

---

## Step 8 — TTF-VLA comparison (cited results, no runs)

**Decided 2026-10-20:** compare against TTF-VLA's published results and method in the write-up instead of running it (the port + runs were cut 2026-10-13, ≈ 35 job-h). The comparison is in findings.md (TTF-VLA section). The notes below are kept for future work.

TTF-VLA (code: `PKU-XLab/TTF-VLA`) is training-free and built for OpenVLA. It never evaluated under controlled corruption, so running it under your corruption protocol is new measurement.

How TTF-VLA works (from the AAAI paper):
- For each visual patch, choose current-frame token or previous-frame token: t̃_t^(i) = t_t^(i) if m_i = 1 else t_{t−1}^(i)
- m_i = m_i^pixel OR m_i^attention
- Pixel mask: grayscale G = 0.299R + 0.587G + 0.114B; mean absolute difference per 14×14 patch between t and t−1; m^pixel = 1 if difference > 0.03
- Attention mask: top-k (k=70) patches by text-to-vision attention from the previous timestep
- Keyframe every K=3 steps: recompute all patches

Two options:
- **Run TTF-VLA on OpenVLA with its own code** under your corruption protocol. Easiest, but a different backbone.
- **Port pixel-only TTF to VLA-Adapter**: apply the pixel-mask token reuse to vision-encoder patch tokens before the projector. Attention-based masking needs LLM attention extraction and is harder. Note that in TTF-VLA's ablation, pixel-only fusion is weaker (and hurts Spatial by 1.5 points), so report it as "pixel-only TTF."

Patch grid: DINOv2/SigLIP use patch size 14; at 224×224 input that is a 16×16 grid **[resolved: `dinosiglip-vit-so-224px`, 256 patches per image]**.

---

## Step 9 — Variant (ii): windowed Gram matrix (cut 2026-10-13, future work)

**Cut** for compute and because Step 5 shows little headroom (see the note at the end of this step). Design kept for the write-up's future-work section.

**Idea:** compute the gate from temporal evidence, averaging **before** the sigmoid. Because σ is nonlinear, this differs from variant (i): (i) smooths independent per-frame decisions; (ii) makes one decision from multi-frame evidence.

Single-frame Gram matrix: G_h = Q_hᵀ K_h ∈ ℝ^(d×d), where Q_h = X′_h W_q and K_h = X′_h.

**Option B, cross-time (primary):**

  G_{h,t}^win = (1/k) Σ_{i=0}^{k−1} Q_{h,t}ᵀ X′_{h,t−i}

Query from the current frame, keys from past frames. A channel carrying real scene content correlates with its own past; resampled sensor noise does not.

**Option A, pooled (ablation):**

  G_{h,t}^pool = (1/k) Σ_{i=0}^{k−1} Q_{h,t−i}ᵀ K_{h,t−i}

Equivalent to concatenating all k frames' tokens. Averages instantaneous covariance; can't separate persistent signal from correlated noise.

The 1/k normalization keeps magnitudes comparable so StableVLA's learned τ transfers.

**Residual initialization (avoid re-alignment):**

  A_{h,t} = σ( τ_h · ( G_{h,t} + tanh(g) · (G_{h,t}^win − G_{h,t}) ) ),  g initialized to 0

At g = 0 the model is exactly StableVLA, so you can warm-start from released weights instead of repeating the Prismatic alignment stage. This mirrors the tanh-gated residual idiom StableVLA and VLA-Adapter already use.

**Training steps:**
1. **Dataloader:** return k consecutive frames per sample instead of single frames. **[verify]** OpenVLA-family code uses an RLDS pipeline (Octo/dlimp lineage) that likely exposes a `window_size` option in its trajectory transforms, set to 1 by default. Check whether VLA-Adapter keeps this. Budget 2+ days.
2. **Memory:** vision encoders are frozen, so run past frames under `torch.no_grad()` and detach past keys X′_{t−i}. Only the current frame needs gradients through Q.
3. **Train** on Spatial and Long only, with StableVLA's config (Step 2), warm-started.
4. **Inference:** ring buffer of the last k−1 frames' X′ per camera view; reset per episode; causal window only.

**Note (2026-10-13):** Option B's cross-time Gram cancels only the noise-covariance part of the shift (E[n_t n_{t−i}ᵀ] = 0 for independent frames). Fixed corruptions' near-equal E0 in Step 5 suggests most of the shift is feature distortion, which Option B also leaves, so its expected headroom is small. Another reason to keep it as future work.

**Gate (superseded by the cut above):** if training hasn't started by Wednesday of week 4, stop. Report (ii) as designed future work and spend the time on deeper analysis of variant (i).

---

## Step 10 — Analysis (weeks 4–5)

**Metrics:**

- Success rate SR per suite, clean and per corruption × severity.
- Robustness gap: Δ = SR_clean − SR_corrupted (smaller is better). Optionally relative retention R = SR_corrupted / SR_clean.
- Horizon sensitivity: compare Δ on Spatial (short) vs. Long (long). Difference-in-differences isolates whether your gain concentrates on long horizons:

  DiD = (Δ_Long^base − Δ_Long^ours) − (Δ_Spatial^base − Δ_Spatial^ours)

  DiD > 0 means the method shrinks the robustness gap more on long tasks.

**Statistics (success rates are binomial):**

- Standard error: SE = √( p(1−p) / n ). At n = 500: p=0.9 → SE≈1.3%; p=0.5 → SE≈2.2%. 95% CI ≈ ±1.96·SE.
- Difference between two configs: SE_diff = √(SE₁² + SE₂²). A 2-point difference at n=500 near p≈0.5 is not significant.
- Report confidence intervals in tables. Don't claim small margins.
- **Paired comparisons (preferred):** evaluation is deterministic and every method sees the same initial states (pair on suite, task_id, episode), so compare two methods with McNemar's test on the discordant episodes. This is far more powerful than the unpaired SE_diff above. Keep the seed fixed across methods.

**Breakdowns to report:**
- Stochastic vs. deterministic corruptions (the key mechanistic prediction from Step 3).
- Gate variation V and openness O for each method (Step 5 metrics), clean vs. corrupted.
- Window size k sweep.
- Clean-task regression: does smoothing hurt clean performance?

---

## Step 11 — Figures and write-up (week 5)

`scripts/make_figures.py` writes `figures/success_by_step.png`, `paired_outcomes.png` (best fix per model × corruption), `horizon_gap.png`, `filter_vs_training.png`, `gate_error_split.png` and `gate_error_vs_success.png` (from `results/gate_premise_results.txt`). Figures show one config per technique (`CONFIGS`: baseline, gate EMA k=4, fixed gate, temporal median k=3, spatial median); the rest are in findings.md tables.

Key figures:
1. Success rate per suite, clean and corrupted, all methods (grouped bars with CIs).
2. Robustness gap Δ on Spatial vs. Long per method (the horizon-sensitivity result).
3. Gate error split into shift vs. flicker per corruption (Step 5 table; mechanism evidence). Extend with stacked E0 bars (shift² + wobble) for the pixel runs (pix-k2, pix-k4, pix-k4-s8) under impulse: pixel smoothing should shrink the shift, gate EMA can't.
4. Gain by corruption type and averaging location (pixel / feature / gate), stochastic vs. deterministic.
5. k sweep (pixel smoothing), with stride 1 vs. stride 8 as two lines (motion-blur ablation).

Candidate figures (to choose from later):
- **Corruption gallery:** `figures/corruptions.png` (done, `scripts/corruption_gallery.py`). Optionally extend with pixel-smoothed inputs (k = 2, k = 4, stride 8) to show denoising vs. motion blur.
- **Pipeline schematic:** pixels → encoder → IB gate → projector → policy, marking where pixel / feature / gate averaging act, annotated with each one's ΔSR.
- **Predicted vs. measured gate-EMA gain:** Step 5 ceiling (≤ 5 / 8 / 9% gate-error cut at k = 2 / 4 / 8) beside gema-k4's measured V reduction and ΔSR; frames Step 6's null result as predicted.
- **Gate scatter (gate values before/after):** hexbin of σ(G) entries, clean (x) vs. corrupted (y), panels for baseline, gema-k4, pix-k4; off-diagonal spread = shift. Needs full gates (`.npz`). Gate EMA passes the first call through, so gema-k4 panels must use calls 2–5 (scene ≈ unchanged); gema-k4 was run without `--gate_save_full_episodes`, so this needs a small rerun (`--trials 2 --gate_save_full_episodes 20`, clean + impulse, < 1 job-h). Optional appendix: one head's 56×56 gate-difference heatmap.
- **Gate flicker over time:** per-call V vs. call index (mean ± band over episodes) for clean, impulse, impulse + each fix. From `gate_calls.jsonl`; no full gates needed.
- **Paired outcome plot:** per fix vs. baseline, episodes fixed vs. broken (McNemar discordant pairs from `compare_runs.py`).
- **Per-task heatmap:** SR for 10 Spatial tasks × (condition, method); which tasks break under noise and which a fix recovers.
- **Success-by-step curves:** cumulative success vs. env steps (CSV `steps` column); shows corruption slowing the policy, not just failing it.
- **Horizon motivation:** Long impulse SR, StableVLA 33% vs. VLA-Adapter-Pro 1% (Spatial 81% vs. 37%); framed as motivation, not a model comparison.
- **Rollout videos:** synchronized grid (clean | corrupted | corrupted + fix) per chosen episode, with a gate-error sparkline under each panel; plus a 5–6 keyframe filmstrip for the PDF. Pick discordant episodes (baseline fails, fix succeeds) from the paired data, and one success + one failure per corruption. Sweeps ran with `--save_rollout_videos False`; eval is deterministic, so rerun only the chosen (task, episode) pairs with videos on.

Mon–Tue: finalize numbers and figures. Wed–Thu: write. Fri: buffer.

---

## Technical reference

### Architecture: where things live

```
image → [DINOv2 + SigLIP] → PROJECTOR → [LLM + ActionQuery] → Raw/AQ latents
         (frozen)             ↑                                      ↓
                    IB-Adapter replaces                    Policy Net + Bridge
                    the MLP here                           Attention (VLA-Adapter)
                                                                     ↓
                                                              action chunk
```

**VLA-Adapter** (arXiv 2509.09372, AAAI 2026) is a whole framework: Prismatic backbone (DINOv2 + SigLIP, Qwen2.5-0.5B), learnable ActionQuery tokens, Raw + ActionQuery latents passed to a Policy network via Bridge Attention (two cross-attentions + one self-attention; Raw injected via tanh(g)), L1 regression policy, frozen VLM backbone.

**StableVLA** (arXiv 2605.18287, ICML 2026) replaces only the vision-to-LLM MLP projector with the Fused IB-Adapter. Everything else is VLA-Adapter.

### IB-Adapter equations

IB principle: min I(X; Z) − β·I(Z; S). StableVLA does **not** use a variational IB or KL loss; it derives that IB over channels is equivalent to sigmoid-gated channel attention.

Per head h (N spatial tokens, d = D/H channels per head):

As implemented (`stablevla/prismatic/util/nn_utils.py`, `EfficientChannelAttention`), with X' = GELU(X W_in):

```
Q_h = X'_h W_q                      # query projection
K_h = X'_h                          # identity key (preserves feature geometry)
G_h = Q_h^T K_h / sqrt(d)           # d x d channel covariance, summed over N tokens
A_h = tau_h * sigmoid(G_h)          # temperature multiplies AFTER the sigmoid (paper: sigmoid(G * tau))
V_h = LayerNorm(fc2(GELU(fc1(X'))))
Z_h = (A_h V_h^T)^T                 # N x d
IB-Adapter(X) = proj(concat_h(Z_h))
```

Fused module (`PrismaticProjector`, `fusedfan` branch): **Z = shared_tail(LayerNorm(MLP(X) + tanh(λ) · IB-Adapter(X)))**
- MLP path: ungated, preserves high-frequency detail.
- A: decides *which* channels pass (per head, per call, input-dependent). Variants (i) and (ii) modify A.
- λ: global scalar, *how much* the gated branch contributes (0.3; a fixed buffer in the code, not learned).
- p_drop: stochastic pathway dropout of the MLP path during training.
- Sigmoid matters: softmax variant loses 16.3 points on corrupted LIBERO.

### Known StableVLA weakness (motivation evidence)

On LIBERO-Long, StableVLA scores 93.6 clean vs. VLA-Adapter's 94.4, and p_drop ≈ 0 there because the IB path attenuates high-frequency detail needed for long-horizon precision. It still wins under corruption (S5 Long 45.3 vs. 26.2).

---

## Gotchas and corrections (avoid repeating)

- StableVLA has no KL term; β is folded into the learnable temperature τ. Trade-off knobs are λ and p_drop.
- TTF-VLA has no memory bank (that's MemoryVLA). It substitutes previous-frame tokens for unchanged patches, comparing frames t and t−1.
- MemoryVLA++ (arXiv 2606.09827) already evaluates a temporal VLA on LIBERO-Plus (73.1% zero-shot). Novelty is temporal *filtering* in the IB gate, not temporal VLAs being untested.
- "Long tasks" is a LIBERO suite, not a LIBERO-Plus perturbation axis. LIBERO-Plus axes: object layout, camera viewpoint, robot initial state, language, lighting, background, sensor noise.
- ImageNet-C here = corruption functions applied to LIBERO frames.
- Running baselines where their papers didn't (LIBERO-Plus, corruptions) is extension, not reproduction.
- Two papers named RobustVLA: 2511.01331 (RL post-training regularization) and 2510.00037 (multi-modal perturbation study).
- Temporal state must reset per episode and use causal windows only.
- Window size counts model calls; check action chunking before interpreting k. (Resolved: 8 env steps per call.)
- The VLA-Adapter baseline is the **Pro** checkpoint; StableVLA is built on Pro.
- In the code, τ multiplies the gate after the sigmoid, and the logits are scaled by 1/√d. The paper's σ(G·τ) is not what runs.
- Upstream installs break on unpinned packages (numpy 2, tensorflow-metadata 1.21, mujoco ≥3.12, PyOpenGL 3.1.0, setuptools ≥82). Pins and reasons live in `scripts/constraints-stablevla.txt` and `scripts/install_stablevla.sh`.
- Separate `run_evals.py` processes don't see each other's jobs: each starts on the first MIG slice, so several at once overload it (and >3 jobs total exceed RAM). Put variants in one runner (`--variant TAG "FLAGS"`, repeatable); a second concurrent runner needs `--max-jobs` and `--device-offset` so the total stays ≤ 3 on free slices.
- The eval script saves an MP4 per episode by default; pass `--save_rollout_videos False` for sweeps (80 GB quota).

---

## Key references and repos

| Item | Link / ID |
|---|---|
| StableVLA | arXiv 2605.18287; code `DAGroup-PKU/HumanNet/.../StableVLA`; weights HF `DAGroup-PKU/StableVLA` |
| VLA-Adapter | arXiv 2509.09372; `OpenHelix-Team/VLA-Adapter` |
| TTF-VLA | arXiv 2508.19257, AAAI 2026 40(22):18452–18459; `PKU-XLab/TTF-VLA` |
| LIBERO | arXiv 2306.03310 |
| LIBERO-Plus | arXiv 2510.13626; `sylvestf/LIBERO-plus` |
| MemoryVLA / ++ | arXiv 2508.19236 / 2606.09827 |
| Sequential IB (theory) | You et al., arXiv 2209.05333 |
| DRIBO (theory) | Fan & Li, ICML 2022, arXiv 2102.13268 |
| imagecorruptions | `pip install imagecorruptions` |
