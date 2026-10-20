# Findings: Temporal Information Bottlenecks for Robust VLA Models

Results per step of [project_plan.md](project_plan.md), which holds the plan, scope, commands, and implementation notes. All runs use StableVLA on LIBERO with 20 episodes per task (n = 200 per suite) unless noted. Per-episode CSVs are in `results/eval/`, paired tests in `results/*.txt`.

## Summary (2026-10-20)

1. Both released checkpoints reproduce on clean LIBERO (Steps 1–2), and StableVLA reproduces its corruption robustness on Spatial (Step 4).
2. Under corruption, about 90% of the IB gate's error is a fixed shift, not frame-to-frame flicker (Step 5). This caps what gate averaging can remove at ≈ 5–9%.
3. Gate EMA is a null, as predicted: it cuts gate flicker 8× and success doesn't move (Step 6).
4. Averaging projector features or frames 8 env steps apart destroys the policy (5.5% and 0.5% success): stale features are fatal, stale gates aren't. Pixel mean at stride 1 shrinks the gate shift but doesn't help: k = 2 is a null, k = 4 loses 11 points (Step 7, Round A).
5. Pending (Round B): temporal median for impulse noise, clean regressions for pixel k = 2 and k = 4, and pixel k = 2 on defocus_blur.

## Results table

Success rate (%), StableVLA unless noted, severity 5. Δ and p are paired against the baseline in the same row group (exact McNemar).

| Suite | Condition | Config | SR | Δ | Discordant (base-only / variant-only) | p |
|---|---|---|---|---|---|---|
| Spatial | clean | baseline | 98.0 | | | |
| Spatial | clean | gema-k4 | 98.5 | +0.5 | 0 / 1 | 1.0 |
| Spatial | impulse_noise | baseline | 80.5 | | | |
| Spatial | impulse_noise | gema-k4 | 78.0 | −2.5 | 18 / 13 | 0.47 |
| Spatial | impulse_noise | pix-k2 | 82.5 | +2.0 | 15 / 19 | 0.61 |
| Spatial | impulse_noise | pix-k4 | 69.5 | −11.0 | 41 / 19 | 0.006 |
| Spatial | impulse_noise | pix-k4-s8 | 0.5 | −80.0 | 160 / 0 | 1e-48 |
| Spatial | impulse_noise | fema-k4 | 5.5 | −75.0 | 150 / 0 | 1e-45 |
| Spatial | impulse_noise | VLA-Adapter Pro | 36.5 | | | |
| Spatial | defocus_blur | baseline | 68.0 | | | |
| Long | impulse_noise | baseline | 33.0 | | | |
| Long | impulse_noise | VLA-Adapter Pro | 1.0 | | | |

**Reading p:** McNemar's test looks only at discordant episodes, where exactly one of the two runs succeeds. With no real difference, each discordant episode is a coin flip between the two runs. p is the chance of a split at least as lopsided as the observed one under that coin flip. p = 0.61 (15 vs. 19) means such a split is common by chance. p = 0.006 (41 vs. 19) means it is rare. With four Round A variants, a Bonferroni threshold of 0.05 / 4 = 0.0125 still passes pix-k4.

---

## Step 0 — Environment

- StableVLA builds on VLA-Adapter **Pro** (`use_pro_version True` in its eval and finetune configs), so the baseline is `VLA-Adapter/LIBERO-{Spatial,Long}-Pro`, not the original checkpoints.
- StableVLA's code runs the VLA-Adapter Pro checkpoint bit-for-bit identically to VLA-Adapter's own code (identical per-episode lengths on 10 seeded episodes). One codebase and one env (`~/envs/stablevla`) serve both models.
- Evaluation is deterministic given seed + initial state, which enables paired statistics.
- Smoke-test throughput: ~35 s per Spatial episode on the A100, ~1.7 CPU cores per process; corruption adds ~10%.

## Step 1 — VLA-Adapter Pro reproduction

**Result (2026-10-13, clean, 50/task, n = 500):** Spatial 99.0 ± 0.4, Long 96.8 ± 0.8 (README: 99.6, 96.4). Both reproduce within 1.4 SE.

## Step 2 — StableVLA reproduction

**Decision (2026-10-11): go.** Released weights load and run (10/10 clean, 10/10 impulse_noise s3 smoke tests).

**Result (2026-10-13, clean, 50/task, n = 500):** Spatial 98.0 ± 0.6 (2.9 SE *above* the paper's 96.2; report it as such, not as an exact match), Long 93.4 ± 1.1 (paper 93.6). All failures are timeouts at the step limit, not crashes.

Paired against VLA-Adapter Pro on the same episodes, StableVLA is significantly worse on clean Long (31 episodes only VLA-Adapter solves vs. 14 only StableVLA solves; p = 0.016), not on Spatial (9 vs. 4, p = 0.27). The Long gap (3.4 points) is larger than the paper's 0.8 because our baseline is Pro; it supports the "IB path costs long-horizon precision" motivation. Failures cluster in the same tasks for both models (Long 6, 8, 9; Spatial 4).

## Step 3 — Corruption behavior

Measured per call (imagecorruptions 1.1.2, the env's pinned versions, 256×256), applying each corruption twice to the same image:
- **Resampled every call:** gaussian/shot/impulse/speckle noise, **fog**, snow, frost, spatter, motion blur, glass blur, elastic transform.
- **Fixed given the image:** defocus/gaussian/zoom blur, jpeg_compression, contrast, brightness, saturate, pixelate.

Fog is therefore stochastic (a new plasma fractal per call) and was replaced by jpeg_compression. The four chosen corruptions cost < 10 ms per frame (glass blur ≈ 0.5 s, zoom blur ≈ 70 ms). `scripts/corruption_gallery.py FRAME` renders `figures/corruptions.png`.

## Step 4 — Baselines

**Result (2026-10-18, s5, 20/task, n = 200):** StableVLA Spatial clean 98.0, impulse_noise 80.5 ± 2.8 (paper 80.8), defocus_blur 68.0 ± 3.3 (paper 65.0); Long impulse_noise 33.0 ± 3.3 (paper 30.2). VLA-Adapter Pro: Spatial impulse_noise 36.5 ± 3.4 (paper 38.0), Long 1.0 ± 0.7 (paper 2.6). Paper numbers are its per-corruption appendix tables (500 episodes); four are within 1 SE of ours, VLA-Adapter Pro Long within 2 (1.6 SE of the difference). (An earlier version of this line compared against the paper's 82.0 / 45.3, which are averages over all 18–19 corruptions.) Paired on Spatial impulse_noise, StableVLA beats VLA-Adapter Pro 100 vs. 12 discordant episodes (p ≈ 2e-18).

StableVLA Spatial clean n20 matches n50 episodes 0–19 on success and steps in 200/200 episodes, so clean runs are deterministic and reusable as paired baselines.

## Step 5 — Gate premise: shift, not flicker

**Finding (2026-10-13): the premise is weak; the gate's corruption error is a shift, not flicker.**

Setup: StableVLA, Spatial, severity 5, 20 episodes per condition (2/task, tag `gate`), each paired with the clean run on the same (task, episode). Analysis: `scripts/gate_premise.py`, output in `results/gate_premise_results.txt`.

V alone can't settle the premise: clean V is mostly real scene change, and V doesn't separate noise that averaging can remove from a fixed offset it can't. Each rollout frame is corrupted only once, so the error is split with two estimators:
- **Wobble** (per-call flicker variance) ≈ (V_corrupt − V_clean) / 2, paired by episode. Consecutive corrupted calls differ by two independent noise draws. Upper bound: trajectory divergence also inflates it.
- **E0** = mean squared gate error at the first model call, where clean and corrupted runs see the identical scene (only observations are corrupted, the sim is deterministic). E0 = shift² + wobble.
- An EMA with span k leaves the shift and cuts iid wobble to wobble/k (stationary EMA variance (1−α)/(1+α) = 1/k), so **wobble / E0 bounds what any gate averaging can remove.**

Validation: on synthetic gates with a known 40% removable share the script estimates 39% (0% for a pure shift). Two independent clean runs give bitwise-identical first-call gates (task 0 ep 0: E0 = 0.0), so E0 is pure corruption effect.

| Condition (s5) | Kind | V ratio vs clean (median) | Wobble | E0 | Removable ≤ | ΔO |
|---|---|---|---|---|---|---|
| defocus_blur | fixed | 1.13 | 0.4e-3 (first 5 calls: 1.4e-3) | 2.36e-2 | 1% | +3.0e-4 |
| jpeg_compression | fixed | 1.11 | 0.8e-3 | 1.91e-2 | 4% | +1.7e-4 |
| gaussian_noise | resampled | 1.40 | 2.2e-3 | 2.66e-2 | 8% | +6.1e-4 |
| impulse_noise | resampled | 1.50 | 2.5e-3 | 2.75e-2 | 9% | +6.1e-4 |

Clean reference: V = 1.21e-2, O = 0.475.

What this shows:
- **Corruption moves the gate a lot:** E0 ≈ 2× a clean call-to-call change (RMS ≈ 0.16 per entry on a [0, 1] gate).
- **About 90% of that is a fixed shift.** Net of the fixed corruptions' estimator floor (0.4–0.8e-3), noise-driven flicker is ≈ 1.5e-3, ≈ 6% of E0. The best case for gate EMA is a 7% (k = 4) to 8% (k = 8) cut in gate error, and only on the IB branch, which enters the projector scaled by tanh(0.3) ≈ 0.29. Raising V by 40–50% looked like signal but is small next to the shift.
- **Fixed corruptions do nearly as much damage** (E0 1.9–2.4e-2) as noise (2.7e-2), so the shift is mostly feature distortion from the encoders, not a noise-covariance term.
- **The gate does not close on noise:** O changes by +0.1%, the wrong direction for "O lower under corruption". With E0 large and O flat, corruption changes *which* channels pass, not *how much*.
- **Mechanism:** by the time per-frame noise reaches the gate it has passed through nonlinear encoders and a Gram sum over N = 512 tokens, which turns it into a mostly fixed offset. Averaging across frames can't remove an offset; averaging has to happen before the nonlinearity, where the noise is still independent per frame.

**Confirmed on all 10 Spatial tasks (2026-10-18, Step 4 runs, E0 from 200 episodes):** impulse_noise E0 2.29e-2, removable ≤ 11%, max EMA cut 5 / 8 / 9% (k = 2 / 4 / 8); defocus_blur E0 2.61e-2, removable ≤ 2%, cut 1%. ≈ 89% (impulse) and ≈ 98% (defocus) of the gate error is a fixed shift.

**Decision (2026-10-13):** Step 5 becomes a headline result, Step 6 shrinks to a confirmatory test, and Step 7's pixel-space smoothing becomes the main experiment.

## Step 6 — Gate EMA (k = 4): null, as predicted

**Result (2026-10-20, Spatial, n = 200 paired):** impulse_noise 78.0 vs. 80.5 (−2.5; 18 vs. 13 discordant, p = 0.47); clean 98.5 vs. 98.0 (0 vs. 1, p = 1). Output in `results/gema_k4_results.txt`.

- **Flicker is irrelevant to success.** The EMA cut gate V 8× (impulse 1.71e-2 → 2.06e-3, clean 1.23e-2 → 1.63e-3) and wobble from 2.4e-3 to 2.2e-4, with no change in success. This holds for flicker from noise and from real scene change alike.
- **No clean regression,** so the gate tolerates being ~32 env steps stale. Feature EMA at the same timing collapses (Step 7), so the gate carries little of the scene state the policy needs.
- E0 is unchanged by construction (the first call passes through), so this run doesn't measure the shift. The planned k sweep is skipped.

## Step 7 — Where to average (Round A, impulse_noise-s5)

**Result (2026-10-20, Spatial, n = 200 paired vs. the 80.5% baseline):** output in `results/step7_roundA.txt` and the gate split in `results/gate_premise_results.txt`. Baseline E0 = 2.29e-2 (200 episodes).

| Config | Where | Timing | SR | Δ | p | E0 | E0 vs. baseline |
|---|---|---|---|---|---|---|---|
| pix-k2 | pixels, mean | 2 frames, 1 step apart | 82.5 | +2.0 | 0.61 | 2.01e-2 | −12% |
| pix-k4 | pixels, mean | 4 frames, 1 step apart | 69.5 | −11.0 | 0.006 | 1.71e-2 | −25% |
| pix-k4-s8 | pixels, mean | 4 frames, 8 steps apart | 0.5 | −80.0 | 1e-48 | 2.34e-2 | +2% |
| fema-k4 | projector output | EMA over calls (8 steps) | 5.5 | −75.0 | 1e-45 | — | — |
| gema-k4 (Step 6) | IB gate | EMA over calls (8 steps) | 78.0 | −2.5 | 0.47 | — | — |

What this shows:
- **Stale features are fatal; stale gates aren't.** Feature EMA and the stride-8 window use the same timing as gate EMA, yet they collapse and gate EMA doesn't. Projector features carry the arm and object state the policy acts on; a lagged copy sends it to where things were.
- **Averaging pixels does shrink the shift** (E0 −12% at k = 2, −25% at k = 4). This confirms the Step 5 mechanism: averaging before the encoder reaches error that averaging after it can't.
- **…but a smaller shift doesn't buy success.** pix-k4 cut E0 the most and lost 11 points, so E0 alone doesn't predict success.
- **Hypothesis, tested in Round B:** a mean is the wrong filter for impulse noise. Salt-and-pepper sets pixels to 0 or 255, so a k-frame mean pulls each pixel's expected value to (1 − p)·x + p·127.5 (contrast cut by p = 0.27 at s5) and smears the speckle over every pixel any frame corrupted. imagecorruptions 1.1.2 flips each channel value independently (skimage `random_noise`, amount 0.27 at s5). On a static random-texture frame with the real `impulse_noise` and `FrameWindow` (11 frames), the share of channel values off by > 2 levels is 27% raw, 47% for mean k = 2, 71% for mean k = 4, but **10% for median k = 3** (analytic: 6(p/2)²(1 − p) + p³ = 0.10) and 4% for median k = 5. Per pixel (any channel wrong): 61% raw, 27% median k = 3. Median k = 3 turns s5 impulse noise (amount 0.27) into roughly s3 (0.09). Not covered: motion between frames, and LIBERO's real images. A second explanation, motion blur over k − 1 env steps, is separated by the pix-k4 clean run.
- **Effects vary by task.** Both pixel configs help task 5, the baseline's worst (5 → 12 and 5 → 14 of 20), and hurt task 9 (12 → 8 and 12 → 0) and task 0 (20 → 17 and 20 → 14). At 20 episodes per task this is suggestive only.
- pix-k4-s8's E0 doesn't drop, likely because its first-call window pairs the call frame with settle step 2, when objects are still moving.

**Long (stage 2):** no Spatial config beats the baseline, so the Long runs are on hold pending Round B.

**Prediction for pix-med3:** the paper's Spatial impulse_noise results are 94.6 / 93.2 / 80.8 at s3 / s4 / s5 (amount 0.09 / 0.17 / 0.27). Median k = 3 leaves ≈ 0.10, so if the leftover noise acts like ordinary impulse noise and 2 env steps of motion cost nothing, pix-med3 should reach ≈ 90–94. Two reasons it may fall short: consecutive outputs share 2 of 3 input frames (noise correlated over time), and moving edges defeat the median.

---

## StableVLA paper: claims vs. our measurements

Source: arXiv 2605.18287 (HTML version, read 2026-10-20 through a summarizing fetch; spot-check numbers against Appendix D of the PDF before citing).

| Topic | Paper | Ours |
|---|---|---|
| Training on corruption | None; only mild crop + color-jitter augmentation (Sec. 4.1.1) | — |
| How the gate gives robustness | Noise channels have low covariance with semantic clusters, so their gate values go "near zero" (App. A); asserted, not measured | Openness changes +0.1% under corruption, and ≈ 90% of the gate error is a fixed shift (Step 5). The gate doesn't close on noise in aggregate; corruption changes which channels pass. |
| Gate behavior over time | Not discussed | Cutting flicker 8× (gate EMA) changes nothing (Step 6) |
| Where it helps | Most on noise (Object impulse s5: 62.8 vs. 0.0); least on blur (Gaussian blur s5: Object 2.4, Long 2.8; motion blur Long 1.0); JPEG barely hurts either model | Defocus moves the gate as much as noise (E0 2.6e-2 vs. 2.3e-2) and leaves 68% success vs. 80.5% (Steps 4–5) |
| Ablations (corrupted LIBERO avg) | Full method 79.1, gated branch only 76.0, softmax gate 62.8 | — |
| Not ablated | λ, p_drop, τ, head count, a fixed (input-independent) gate | Fixed-gate test is a plan candidate (Step 7) |
| Per-corruption s5 baselines | Spatial impulse 80.8, defocus 65.0; Long impulse 30.2; VLA-Adapter Pro 38.0 / 2.6 | 80.5, 68.0; 33.0; 36.5 / 1.0 (Step 4) |

Takeaways for the write-up:
- The paper doesn't measure the gate. Our Step 5 measurements don't show it closing on noise. Caveat: openness is an average over all entries, so some entries could close while others open.
- The paper's VLA-Adapter and StableVLA are separately trained, so its robustness gain could come from training (pathway dropout p_drop = 0.3 on Spatial, the gated branch's features) rather than from the gate adapting to each frame at inference. Step 6 points the same way; the fixed-gate test would settle it.
- The temporal angle is new: the paper has no frame-to-frame analysis.

---

## Why temporal smoothing doesn't help (synthesis so far)

Each averaging location fails for its own reason:

| Location | Result | Why |
|---|---|---|
| IB gate (Step 6) | Null | The gate's corruption error is ≈ 90% a fixed shift (Step 5); averaging over time removes only the ≈ 10% that flickers, and cutting flicker 8× changes nothing. |
| Projector features (Step 7) | Collapse (5.5%) | Averaging every token over 32 env steps hands the policy a lagged scene; stale features are fatal. |
| Pixels, 8 steps apart (Step 7) | Collapse (0.5%) | Same staleness, applied to the input. |
| Pixels, mean, 1 step apart (Step 7) | k = 2 null, k = 4 −11 | Shrinks the gate shift (E0 −12 / −25%) but a mean is the wrong filter for impulse noise: it spreads sparse speckle into dense low-contrast noise. Pending: median (pix-med3), motion check (pix-k4 clean). |
| Any location, fixed corruption | Expected null | A corruption that is identical every frame can't be averaged away. Pending: pix-k2 defocus. |

Open: whether any temporal filter helps on Long. That runs only if a Spatial config wins (pix-med3 is the remaining candidate).

---

## TTF-VLA comparison (cited, not run)

Source: arXiv 2508.19257 (AAAI 2026), read 2026-10-20 through a summarizing fetch; spot-check numbers against the PDF before citing.

**Method.** TTF-VLA is training-free and fuses at the vision-token level, between the vision encoder and the LLM. For each 14 × 14 patch it keeps the current token if the patch changed (mean absolute grayscale difference from the previous frame > 0.03) or is among the top-70 patches by the previous step's text-to-vision attention. Otherwise it reuses the previous frame's token. Every K = 3 steps a keyframe recomputes all tokens. Fusion is hard (keep or reuse), not a weighted average.

**Results (OpenVLA-7B, clean LIBERO, 200 episodes per suite, unpaired):**

| Model | Spatial | Object | Goal | Long |
|---|---|---|---|---|
| OpenVLA | 82.0 | 66.5 | 77.0 | 48.0 |
| + TTF | 84.5 | 72.5 | 79.0 | 53.5 |
| VLA-Cache | 84.0 | 69.0 | 77.0 | 55.0 |
| + TTF | 84.0 | 73.0 | 81.0 | 58.0 |

Ablations: pixel mask only 70.4 average (Spatial 80.5, below baseline), attention mask only 71.3, both 72.4. Keyframe interval: best at K = 3, stable to ≈ 15, degrading from ≈ 20 ("error accumulation"). No controlled corruption evaluation.

**Compare and contrast:**
- **Same lesson on staleness.** TTF's reuse of old tokens degrades as the keyframe interval grows, matching our feature-EMA collapse. TTF avoids it by reusing only patches that haven't changed and refreshing everything every 3 steps; our feature EMA mixed every token, moving or not, over 32 env steps.
- **Different target.** TTF improves clean performance on a weaker base model (OpenVLA Long 48%), where reusing tokens for the static background stabilizes the input. We target corruption on a strong one (StableVLA clean Spatial 98%, Long 93.4%), where clean headroom is small.
- **TTF's mask can't act under our corruptions.** On a static scene, two independent impulse s5 frames differ by a median of 0.19 per patch (impulse s3: 0.08; gaussian s5: 0.24), so 100% of patches exceed the 0.03 threshold, every token is recomputed, and TTF reduces to the baseline. Under defocus blur, patches don't change (0.000), so TTF reuses normally, but the reused token is just as blurred. Neither kind of corruption is removed. (Synthetic check with the real imagecorruptions functions on a smooth texture; assumes the threshold is on a [0, 1] grayscale.)
- **Long-horizon gain.** TTF's largest gain is on Long (+5.5 for OpenVLA, +3.0 for VLA-Cache), which fits the idea that temporal context matters more over long horizons. These are unpaired at n = 200, so +5.5 is ≈ 1.1 SE of the difference.
- **Takeaway for the write-up:** temporal reuse can help when it is selective (only static, unattended patches) and frequently refreshed. It doesn't address per-frame corruption: resampled noise defeats change detection, and fixed corruption is the same in every frame.
