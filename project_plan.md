# Execution Guide: Temporal Information Bottlenecks for Robust VLA Models

Context file for continuing work in new chat sessions. Class project (~5 weeks, started early Oct 2026): reproduce StableVLA, then make its per-frame Information Bottleneck (IB) gate temporal and test robustness to visual corruption, especially on long-horizon tasks.

**Scope (default, pending final decision):** StableVLA + VLA-Adapter on LIBERO-Spatial and LIBERO-Long; 4 corruption types at severities 3 and 5; LIBERO-Plus zero-shot (camera + noise dimensions). Variant (i) gate averaging is the core deliverable. Variant (ii) windowed Gram matrix is a stretch goal, otherwise future work.

Items marked **[verify]** are inferred from papers, not from reading the code. Check them in the repo before relying on them.

---

## Step overview and schedule

| Step | Task | Week | Required? |
|---|---|---|---|
| 0 | Environment + feasibility checks | Days 1–2 | Yes |
| 1 | Reproduce VLA-Adapter | 1 | Yes |
| 2 | Reproduce StableVLA | 1 | Yes (fallback exists) |
| 3 | Corruption pipeline | 1 | Yes |
| 4 | Baseline evaluation (LIBERO + LIBERO-Plus) | 2 | Yes |
| 5 | Gate instrumentation | 2 | Yes |
| 6 | Variant (i): gate averaging | 3 | Yes, core result |
| 7 | Controls | 3 | Yes |
| 8 | TTF-VLA baseline | 3–4 | Recommended |
| 9 | Variant (ii): windowed Gram matrix | 4 | Stretch |
| 10 | Analysis | 4–5 | Yes |
| 11 | Figures + write-up | 5 | Yes |

Milestones: complete reportable result (Steps 0–7) by end of week 3. Decide on Step 9 by Wednesday of week 4. No new experiments in week 5.

---

## Step 0 — Environment and feasibility checks (days 1–2)

Do these first; they determine whether the plan is viable.

1. **GPU access.** Confirm GPU type, memory, and hours available. VLA-Adapter reports ~8 hours training per suite on one consumer GPU. Evaluation rollouts will cost more than training.
2. **Clone VLA-Adapter** (`OpenHelix-Team/VLA-Adapter`). Follow its README to install LIBERO (MuJoCo/robosuite). Run one evaluation episode with a released LIBERO checkpoint. Most setup time is lost here (simulator versions, rendering backend like EGL/OSMesa for headless servers).
3. **Get StableVLA.** Code: `DAGroup-PKU/HumanNet/tree/main/src/model/StableVLA`. Weights: HuggingFace `DAGroup-PKU/StableVLA`. Confirm the checkpoint loads and produces actions.
   - If it works: skip the vision-language alignment stage entirely by warm-starting from these weights.
   - If it doesn't: fallback is to port the IB-Adapter (~60 lines, see Technical Reference) into VLA-Adapter yourself and compare against StableVLA's published numbers.
4. **Install LIBERO-Plus** (`sylvestf/LIBERO-plus`). It is a drop-in replacement (`pip install -e .`), so install it in a separate environment or confirm it doesn't break standard LIBERO.
5. `pip install imagecorruptions` for the corruption pipeline.

**Check while exploring the code [verify]:**
- How often the policy is queried. VLA-Adapter predicts action chunks; if the model is called once per chunk rather than every env step, "k frames" in the temporal gate means k *model calls*, spanning k × chunk-execution steps. This changes what window size means.
- Whether the third-person and wrist camera images go through the projector separately or concatenated. If separately, temporal buffers must be per camera view.
- Where the projector class lives in the Prismatic code path and how the IB-Adapter forward computes `A`.

---

## Step 1 — Reproduce VLA-Adapter (week 1)

**Goal:** confirm the pipeline works end to end before touching StableVLA.

1. Evaluate the released VLA-Adapter checkpoint on LIBERO-Spatial clean. Target ~97%.
2. If time permits, also run LIBERO-Long clean (StableVLA reports VLA-Adapter at 94.4).
3. Record per-task success, not just the suite average.

If the released checkpoint reproduces, you don't need to retrain VLA-Adapter.

---

## Step 2 — Reproduce StableVLA (week 1)

**Goal:** match published numbers on LIBERO-Spatial.

Targets (from the paper):
- Spatial clean ~96.2; severity 3 / 4 / 5 ~94.3 / 92.1 / 82.0
- Long clean 93.6 (VLA-Adapter 94.4); Long severity 5: 45.3 (VLA-Adapter 26.2)

Published fine-tuning config, needed if you retrain: LoRA rank 64, LR 2e-4, batch 64–128 depending on suite, λ = 0.3, stochastic pathway dropout p_drop 0.0–0.4 per suite (≈0 on Long).

**Go/no-go at end of week 1:** if StableVLA inference does not run, switch to the fallback in Step 0.3. Write the decision down.

Note: StableVLA evaluates 50 episodes per task, 500 per suite. TTF-VLA uses 20 per task, 200 per suite.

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

**Choose corruption types deliberately.** Some corruptions are stochastic (resampled each call: gaussian_noise, shot_noise, impulse_noise) and some are deterministic given the image (gaussian_blur, defocus_blur, fog, jpeg_compression, contrast). Temporal averaging can only cancel noise that changes frame to frame. Prediction: temporal methods help much more on stochastic corruptions than deterministic ones. Pick at least two of each, e.g.:

| Family | Type | Per-frame behavior |
|---|---|---|
| Noise | gaussian_noise | stochastic |
| Noise | impulse_noise | stochastic |
| Blur | defocus_blur | deterministic |
| Digital/weather | jpeg_compression or fog | deterministic |

Severities 3 and 5. Glass blur is very slow; StableVLA dropped it outside Spatial.

**[verify]** Match StableVLA's protocol on which camera(s) are corrupted (third-person only, or both third-person and wrist). Check their evaluation code.

---

## Step 4 — Baseline evaluation (week 2)

Run VLA-Adapter and StableVLA on:
- LIBERO-Spatial and LIBERO-Long: clean + 4 corruption types × severities {3, 5}
- LIBERO-Plus zero-shot (trained on standard LIBERO, no LIBERO-Plus fine-tuning): camera viewpoint and sensor noise dimensions

**Budget evaluation compute.** Rollout count = suites × conditions × episodes. With 2 suites × 9 conditions (1 clean + 4 × 2) × 500 episodes = 9,000 rollouts per model configuration. Long episodes can run several hundred env steps. Recommendations:
- Use 20 episodes per task (200 per suite) for sweeps and exploratory runs; use the full 50 per task only for final configurations.
- Run environments in parallel processes if memory allows.
- Log results per episode to disk as they finish so a crash doesn't lose progress.
- Script runs to go unattended; start long jobs overnight.

Draft the full results table now with empty cells and fill it in as numbers arrive.

---

## Step 5 — Gate instrumentation (week 2)

**Goal:** check the premise before building anything. If StableVLA's gate is already temporally stable under corruption, temporal smoothing has nothing to fix.

Log the gate `A_h` (one d × d matrix per head per model call) during clean and corrupted rollouts. Compute per episode:

**Temporal gate variation** (how much the gate flickers between consecutive calls):

  V = (1 / (H·(T−1))) Σ_h Σ_{t=2..T} ‖A_{h,t} − A_{h,t−1}‖_F² / d²

**Mean gate openness** (how much is passed through):

  O = mean over h, t, and all entries of A_{h,t}

What to look for:
- V higher under stochastic corruption than clean → temporal smoothing has signal to remove. Premise supported.
- V similar between clean and corrupted → premise weak. Pivot the framing to a measurement result explaining why.
- O lower under corruption → gate is closing on noise as designed.

Storing full gates is large (H × d² floats per call). Store V and O online, plus full gates for a handful of episodes for visualization.

---

## Step 6 — Variant (i): gate averaging (week 3, core result)

**Idea:** smooth the gate over time **after** the sigmoid. Inference-only: no new parameters, no retraining, no dataloader change.

Single-frame gate (StableVLA): A_{h,t} = σ(G_{h,t} · τ_h)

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
        self.state = {}          # key: (view_id, layer/head id) -> tensor

    def reset(self):             # CALL AT EVERY EPISODE START
        self.state = {}

    def __call__(self, key, A):  # A: gate tensor for this call
        prev = self.state.get(key)
        A_bar = A if prev is None else self.alpha * prev + (1 - self.alpha) * A
        self.state[key] = A_bar.detach()
        return A_bar
```

Hook it into the IB-Adapter forward right after `A = sigmoid(G * tau)` and before `Z = V @ A`. Keep a separate state per camera view if views pass through the projector separately.

**Experiments:** k ∈ {2, 4, 8} (EMA and/or sliding window) on Spatial and Long, clean + corrupted. TTF-VLA's keyframe sweep found its best interval at K=3 and degradation beyond ~15–20, which supports small windows.

**Critical:** reset state at every episode boundary. A missed reset leaks the previous episode's gate into the next and looks like method failure.

---

## Step 7 — Controls (week 3)

Controls answer: "is the gain from smoothing the *gate* specifically, or from any temporal smoothing?"

True frame stacking (feeding k frames of tokens to the LLM) changes the input length and needs retraining, so for an inference-only comparison use matched training-free controls:

1. **Pixel-space smoothing:** average the last k input images before encoding. Tests whether simple denoising of the input explains the gain.
2. **Feature-space smoothing:** EMA on the projector output Z instead of the gate A. Tests whether the gate is the right place to apply temporal context.

If gate averaging beats both, the gate is the right intervention point. If pixel smoothing matches it, the method reduces to input denoising, which is still a reportable finding.

If variant (ii) is trained, add retrained frame stacking as its control.

---

## Step 8 — TTF-VLA baseline (weeks 3–4, recommended)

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

Patch grid: DINOv2/SigLIP use patch size 14; at 224×224 input that is a 16×16 grid **[verify input resolution]**.

---

## Step 9 — Variant (ii): windowed Gram matrix (week 4, stretch)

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

**Gate:** if training hasn't started by Wednesday of week 4, stop. Report (ii) as designed future work and spend the time on deeper analysis of variant (i).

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

**Breakdowns to report:**
- Stochastic vs. deterministic corruptions (the key mechanistic prediction from Step 3).
- Gate variation V and openness O for each method (Step 5 metrics), clean vs. corrupted.
- Window size k sweep.
- Clean-task regression: does smoothing hurt clean performance?

---

## Step 11 — Figures and write-up (week 5)

Key figures:
1. Success rate per suite, clean and corrupted, all methods (grouped bars with CIs).
2. Robustness gap Δ on Spatial vs. Long per method (the horizon-sensitivity result).
3. Gate variation V, clean vs. corrupted (mechanism evidence).
4. Gain by corruption type, stochastic vs. deterministic.
5. k sweep.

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

```
Q_h = X'_h W_q            # query projection
K_h = X'_h                # identity key (preserves feature geometry)
G_h = Q_h^T K_h           # d x d channel covariance, summed over N tokens
A_h = sigmoid(G_h * tau_h)    # gate; tau_h learnable, absorbs beta
V_h = Norm(GELU(X_h W_v1) W_v2)
Z_h = V_h A_h             # N x d
IB-Adapter(X) = concat_h(Z_h)
```

Fused module: **Z = MLP(X) + tanh(λ) · IB-Adapter(X)**
- MLP path: ungated, preserves high-frequency detail.
- A: decides *which* channels pass (per head, per call, input-dependent). Variants (i) and (ii) modify A.
- λ: global scalar, *how much* the gated branch contributes (0.3).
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
- Window size counts model calls; check action chunking before interpreting k.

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
