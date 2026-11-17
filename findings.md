# Findings: Temporal Information Bottlenecks for Robust VLA Models

Results per step of [project_plan.md](project_plan.md), which holds the plan, scope, commands, and implementation notes. All runs use StableVLA on LIBERO with 20 episodes per task (n = 200 per suite) unless noted. Per-episode CSVs are in `results/eval/`, paired tests in `results/*.txt`.

## Summary (2026-10-29)

1. Both released checkpoints reproduce on clean LIBERO (Steps 1–2), and StableVLA reproduces its corruption robustness on Spatial (Step 4).
2. Under corruption, about 90% of the IB gate's error is a fixed shift, not frame-to-frame flicker (Step 5). This caps what gate averaging can remove at ≈ 5–9%.
3. Gate EMA is a null, as predicted: it cuts gate flicker 8× and success doesn't move (Step 6).
4. **The input-adaptive gate isn't where StableVLA's robustness comes from.** Replacing σ(G) with its clean mean, a constant that removes 100% of the gate's corruption error, leaves success unchanged on clean (98.5), impulse_noise (78.5 vs. 80.5) and defocus_blur (69.5 vs. 68.0) (Step 7, Round C). Gate error is a symptom: a spatial median leaves half of it and reaches clean success.
5. Averaging projector features or frames 8 env steps apart destroys the policy (5.5% and 0.5% success): stale features are fatal, stale gates aren't. Every pixel window costs motion lag on clean, growing with its span: 1 env step free, 2 steps −4.5, 3 steps −7.5 (Step 7).
6. **Temporal filtering helps only as denoising.** Temporal median k = 3 gains +6.0 on Spatial impulse (n.s.) and +23.5 on Long (p = 9e-8); a single-frame 3×3 spatial median, with no lag, beats it by +12.0 and +37.0 and reaches clean success on both suites (Spatial 80.5 → 98.5, Long 33.0 → 93.5) at no clean cost (Step 7, Round C and Long).
7. No temporal method has a horizon-specific benefit: temporal median recovers the same share of the impulse headroom on Long (39%) as on Spatial (34%) ([analysis.md](analysis.md)).
8. Nothing tested helps fixed corruption: on defocus_blur, every pixel filter and gate-side config lands within −3.5 to +1.5 (all n.s.). Defocus is the remaining s5 gap (68.0 vs. 98.0 clean).
9. **The spatial median is an impulse-noise fix, not a general denoiser.** On Spatial gaussian_noise s5 it is null (74.5 → 73.5, p = 0.88); the 23.5-point gaussian gap stays (Step 7, extra runs). The matched filter, a σ = 2 Gaussian blur, is null too (75.5, p = 0.89; clean 96.5, p = 0.38): clipping leaves a fixed ≈ 23% contrast loss that no denoiser removes (Step 7, gaussian blur).
10. **Once impulse noise is filtered, StableVLA's training adds nothing.** The same 3×3 median lifts VLA-Adapter Pro from 36.5 to 96.5 on Spatial impulse (p = 7e-34), not different from StableVLA + median at 98.5 (7 / 3 discordant, p = 0.34). StableVLA's 44-point lead over VLA-Adapter Pro there is matched by a free, training-free filter. Tested on Spatial impulse only (Step 7, extra runs).

## Results table

Success rate (%), StableVLA unless noted, severity 5. Δ and p are paired against the baseline in the same row group (exact McNemar).

| Suite | Condition | Config | SR | Δ | Discordant (base-only / variant-only) | p |
|---|---|---|---|---|---|---|
| Spatial | clean | baseline | 98.0 | | | |
| Spatial | clean | gema-k4 | 98.5 | +0.5 | 0 / 1 | 1.0 |
| Spatial | clean | pix-k2 | 98.0 | 0.0 | 0 / 0 | 1.0 |
| Spatial | clean | pix-k4 | 90.5 | −7.5 | 16 / 1 | 3e-4 |
| Spatial | clean | gate-fixed | 98.5 | +0.5 | 1 / 2 | 1.0 |
| Spatial | clean | pix-med3 | 93.5 | −4.5 | 9 / 0 | 0.004 |
| Spatial | clean | pix-smed3 | 98.5 | +0.5 | 0 / 1 | 1.0 |
| Spatial | clean | pix-gblur2 | 96.5 | −1.5 | 4 / 1 | 0.38 |
| Spatial | impulse_noise | baseline | 80.5 | | | |
| Spatial | impulse_noise | gema-k4 | 78.0 | −2.5 | 18 / 13 | 0.47 |
| Spatial | impulse_noise | pix-k2 | 82.5 | +2.0 | 15 / 19 | 0.61 |
| Spatial | impulse_noise | pix-k4 | 69.5 | −11.0 | 41 / 19 | 0.006 |
| Spatial | impulse_noise | pix-k4-s8 | 0.5 | −80.0 | 160 / 0 | 1e-48 |
| Spatial | impulse_noise | fema-k4 | 5.5 | −75.0 | 150 / 0 | 1e-45 |
| Spatial | impulse_noise | pix-med3 | 86.5 | +6.0 | 15 / 27 | 0.088 |
| Spatial | impulse_noise | gate-fixed | 78.5 | −2.0 | 18 / 14 | 0.60 |
| Spatial | impulse_noise | pix-smed3 | 98.5 | +18.0 | 2 / 38 | 1.5e-9 |
| Spatial | impulse_noise | VLA-Adapter Pro | 36.5 | | | |
| Spatial | impulse_noise | VLA-Adapter Pro + pix-smed3 | 96.5 | +60.0 | 2 / 122 | 7e-34 |
| Spatial | gaussian_noise | baseline | 74.5 | | | |
| Spatial | gaussian_noise | pix-smed3 | 73.5 | −1.0 | 22 / 20 | 0.88 |
| Spatial | gaussian_noise | pix-gblur2 | 75.5 | +1.0 | 26 / 28 | 0.89 |
| Spatial | defocus_blur | baseline | 68.0 | | | |
| Spatial | defocus_blur | pix-k2 | 67.5 | −0.5 | 25 / 24 | 1.0 |
| Spatial | defocus_blur | gema-k4 | 66.0 | −2.0 | 20 / 16 | 0.62 |
| Spatial | defocus_blur | gate-fixed | 69.5 | +1.5 | 16 / 19 | 0.74 |
| Spatial | defocus_blur | pix-med3 | 67.0 | −1.0 | 29 / 27 | 0.89 |
| Spatial | defocus_blur | pix-smed3 | 64.5 | −3.5 | 20 / 13 | 0.30 |
| Long | clean | baseline | 93.0 | | | |
| Long | clean | pix-med3 | 92.0 | −1.0 | 9 / 7 | 0.80 |
| Long | clean | pix-smed3 | 94.5 | +1.5 | 4 / 7 | 0.55 |
| Long | impulse_noise | baseline | 33.0 | | | |
| Long | impulse_noise | pix-med3 | 56.5 | +23.5 | 16 / 63 | 9e-8 |
| Long | impulse_noise | pix-smed3 | 93.5 | +60.5 | 3 / 124 | 4e-33 |
| Long | impulse_noise | VLA-Adapter Pro | 1.0 | | | |

Long clean baseline: the n50 run's episodes 0–19 per task (deterministic, Step 4).

**Reading p:** McNemar's test looks only at discordant episodes, where exactly one of the two runs succeeds. With no real difference, each discordant episode is a coin flip between the two runs. p is the chance of a split at least as lopsided as the observed one under that coin flip. p = 0.61 (15 vs. 19) means such a split is common by chance. p = 0.006 (41 vs. 19) means it is rare. The table's 27 variant comparisons plus smed3 vs. med3 on both suites and StableVLA vs. VLA-Adapter Pro under smed3 make 30; a Bonferroni threshold of 0.05 / 30 = 0.0017 passes the two collapses, pix-k4 clean, all three pix-smed3 impulse gains, Long pix-med3, and both smed3-vs-med3 comparisons. pix-med3 clean (0.004) and pix-k4 impulse (0.006) miss it; see [analysis.md](analysis.md).

---

## Step 0 — Environment

- StableVLA builds on VLA-Adapter **Pro** (`use_pro_version True` in its eval and finetune configs), so the baseline is `VLA-Adapter/LIBERO-{Spatial,Long}-Pro`, not the original checkpoints.
- StableVLA's code runs the VLA-Adapter Pro checkpoint bit-for-bit identically to VLA-Adapter's own code (identical per-episode lengths on 10 seeded episodes). One codebase and one env (`~/envs/stablevla`) serve both models.
- Evaluation is deterministic given seed + initial state on clean input (Step 4), which enables paired statistics. Corrupted reruns of a subset of episodes (the video reruns) differ from the sweep on 1–4 of 8 episodes per condition, defocus included; pairs within a sweep are unaffected.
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

**Result (2026-10-18, s5, 20/task, n = 200):** StableVLA Spatial clean 98.0, impulse_noise 80.5 ± 2.8 (paper 80.8), defocus_blur 68.0 ± 3.3 (paper 65.0); Long impulse_noise 33.0 ± 3.3 (paper 30.2). VLA-Adapter Pro: Spatial impulse_noise 36.5 ± 3.4 (paper 38.0), Long 1.0 ± 0.7 (paper 2.6). Paper numbers are its per-corruption tables (Appendix C.2, Tables 6–7; 500 episodes); four are within 1 SE of ours, VLA-Adapter Pro Long within 2 (1.6 SE of the difference). (An earlier version of this line compared against the paper's 82.0 / 45.3, which are averages over all 18–19 corruptions.) Paired on Spatial impulse_noise, StableVLA beats VLA-Adapter Pro 100 vs. 12 discordant episodes (p ≈ 2e-18).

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

## Step 7 — Where to average

**Round A result (2026-10-20, impulse_noise-s5, Spatial, n = 200 paired vs. the 80.5% baseline):** output in `results/step7_roundA.txt` and the gate split in `results/gate_premise_results.txt`. Baseline E0 = 2.29e-2 (200 episodes).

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
- **Hypothesis, tested in Round B:** a mean is the wrong filter for impulse noise. Salt-and-pepper sets pixels to 0 or 255, so a k-frame mean pulls each pixel's expected value to (1 − p)·x + p·127.5 (contrast cut by p = 0.27 at s5) and smears the speckle over every pixel any frame corrupted. imagecorruptions 1.1.2 flips each channel value independently (skimage `random_noise`, amount 0.27 at s5). On a static random-texture frame with the real `impulse_noise` and `FrameWindow` (11 frames), the share of channel values off by > 2 levels is 27% raw, 47% for mean k = 2, 71% for mean k = 4, but **10% for median k = 3** (analytic: 6(p/2)²(1 − p) + p³ = 0.10) and 4% for median k = 5. Per pixel (any channel wrong): 61% raw, 27% median k = 3. Median k = 3 turns s5 impulse noise (amount 0.27) into roughly s3 (0.09). Not covered: motion between frames, and LIBERO's real images. A second explanation, motion blur over k − 1 env steps, is separated by the pix-k4 clean run. **Round B outcome:** motion blur is the larger cause; pix-k4 loses 7.5 points on clean, leaving ≈ 3.5 of its 11-point impulse loss for the mean's effect on the noise.
- Per-task differences (e.g. task 5: 5 → 12 and 5 → 14 of 20) are within chance: Round B's near-null defocus run moves single tasks by up to 9 episodes.
- pix-k4-s8's E0 doesn't drop, likely because its first-call window pairs the call frame with settle step 2, when objects are still moving.

**Prediction for pix-med3 (made before Round B):** the paper's Spatial impulse_noise results are 94.6 / 93.2 / 80.8 at s3 / s4 / s5 (amount 0.09 / 0.17 / 0.27). Median k = 3 leaves ≈ 0.10, so if the leftover noise acts like ordinary impulse noise and 2 env steps of motion cost nothing, pix-med3 should reach ≈ 90–94. It may fall short through motion lag and moving edges, which defeat the median. (Model calls are 8 env steps apart and the window spans 3, so the policy never sees two outputs that share an input frame.)

**Round B result (2026-10-20, Spatial, n = 200 paired):** output in `results/step7_roundB.txt`, E0 in `results/gate_premise_results.txt`. Lag = extra env steps on episodes both runs solve, variant − baseline, median (`compare_runs.py`); it measures how much a config slows the policy.

| Config | Condition | SR | Δ | Discordant | p | E0 | Lag |
|---|---|---|---|---|---|---|---|
| pix-k2 | clean | 98.0 | 0.0 | 0 / 0 | 1 | — | +3 |
| pix-k4 | clean | 90.5 | −7.5 | 16 / 1 | 3e-4 | — | +9 |
| pix-k2 | defocus_blur | 67.5 | −0.5 | 25 / 24 | 1 | 2.61e-2 (unchanged) | +3 |
| pix-med3 | impulse_noise | 86.5 | +6.0 | 15 / 27 | 0.088 | 1.74e-2 (−24%) | +5 |

Round A lags on impulse_noise: pix-k2 +2, pix-k4 +11, gema-k4 +1. pix-med3 vs. pix-k2 on impulse_noise: +4.0 (11 / 19, p = 0.2).

What this shows:
- **Motion lag costs success.** A window spanning 1 env step (k = 2) slows the policy by ≈ 3 steps and costs nothing on clean; one spanning 3 steps (k = 4) slows it by ≈ 9 and loses 7.5 points on clean. Most of pix-k4's impulse loss is lag, not the mean's effect on the noise.
- **Fixed corruption can't be averaged (prediction confirmed).** On defocus_blur, pixel mean k = 2 leaves E0 at 2.61e-2 and success at 68.0 → 67.5.
- **Median beats mean but misses the prediction.** pix-med3 gains 6 points (not significant), short of 90–94. Its lag (+5) sits between pix-k2 (free on clean) and pix-k4 (−7.5 on clean), so a few points of motion cost likely offset part of a larger denoising gain. pix-med3 clean (Round C) measures that cost.
- **E0 doesn't predict success.** pix-med3 and pix-k4 shrink E0 equally (1.74 vs. 1.71e-2) yet succeed at 86.5 vs. 69.5. E0 is measured on the static first frame, so it sees denoising but not lag.
- **Outcomes under corruption are fragile.** A near-null change (pix-k2 on defocus) flips 49 of 200 episodes, split evenly, vs. 0 of 200 on clean. Single tasks move by up to 9 of 20 episodes by chance (task 6: 6 → 15), so per-task effects aren't evidence.
- Median k = 5 (the planned follow-up) is dropped: its window spans 4 env steps, more lag than pix-k4.

**Round C design:** fixed gate on impulse_noise and clean (see the paper section); pix-med3 clean; and `pix-smed3`, a single-frame 3×3 spatial median on impulse_noise and clean, the no-lag denoising control. On a static synthetic frame with s5 impulse noise (skimage s&p, amount 0.27), the 3×3 spatial median leaves 0.8% of channel values off by > 2 levels vs. 10% for temporal median k = 3, but the frame is smooth, so this misses the spatial median's loss of fine detail. If pix-smed3 matches or beats pix-med3, the median's gain is denoising, not temporal.

**Round C result (2026-10-22, Spatial, n = 200 paired):** output in `results/step7_roundC.txt`, E0 in `results/gate_premise_results.txt` (pixel configs vs. their own clean run).

| Config | Condition | SR | Δ | Discordant | p | E0 | Lag |
|---|---|---|---|---|---|---|---|
| gate-fixed | clean | 98.5 | +0.5 | 1 / 2 | 1 | — | 0 |
| gate-fixed | impulse_noise | 78.5 | −2.0 | 18 / 14 | 0.60 | 0 (by construction) | 0 |
| pix-med3 | clean | 93.5 | −4.5 | 9 / 0 | 0.004 | — | +7 |
| pix-smed3 | clean | 98.5 | +0.5 | 0 / 1 | 1 | — | +1 |
| pix-smed3 | impulse_noise | 98.5 | +18.0 | 2 / 38 | 1.5e-9 | 1.20e-2 (−48%) | −2 |

pix-smed3 vs. pix-med3 on impulse_noise: +12.0 (2 / 26, p = 3e-6).

What this shows:
- **Per-input gating does no robustness work.** The fixed gate is σ(G)'s mean over the clean run, so it is the same under clean and corrupted input and removes all of the gate's corruption error. Success doesn't move on clean or impulse (and defocus, below). StableVLA's robustness comes from its trained weights, not from a gate that adapts to each frame. Caveat: the fixed gate is still a learned, channel-specific mask, so this doesn't show the gated branch is useless, only that its input dependence is.
- **The median's gain is denoising, not temporal.** The spatial median recovers clean success under impulse noise, costs nothing on clean, and beats the temporal median by 12 points. The temporal median pays lag (−4.5 on clean, lag +7) for weaker denoising.
- **Gate error is a symptom.** smed3 leaves E0 at 1.20e-2 (0.9× a clean call-to-call change) and reaches clean success; the fixed gate cuts it to 0 and gains nothing. What matters is whether the features the gate passes are corrupted. pix-med3 and pix-k4 have equal E0 (1.75 vs. 1.71e-2) and 86.5 vs. 69.5 SR, so E0 also misses lag.
- smed3 speeds corrupted episodes up (lag −2; baseline impulse episodes run +3 steps longer than clean), so noise slows the policy as well as failing it.

**Defocus result (2026-10-23, Spatial, defocus_blur-s5, n = 200 paired vs. 68.0):** output in `results/step7_defocus.txt`.

| Config | SR | Δ | Discordant | p | E0 | Lag |
|---|---|---|---|---|---|---|
| gema-k4 | 66.0 | −2.0 | 20 / 16 | 0.62 | — | 0 |
| gate-fixed | 69.5 | +1.5 | 16 / 19 | 0.74 | 0 (by construction) | 0 |
| pix-med3 | 67.0 | −1.0 | 29 / 27 | 0.89 | 2.63e-2 (+1%) | +6 |
| pix-smed3 | 64.5 | −3.5 | 20 / 13 | 0.30 | 2.60e-2 (0%) | 0 |

- **Fixed corruption is untouched by every location (prediction confirmed).** Neither filter changes E0, and no config moves success beyond chance. A median removes outliers, not blur, and a blur that is identical every frame has nothing for a temporal window to average.
- The fixed gate is null here too, so per-input gating doesn't help on blur either.
- Fragility again: pix-med3 flips 56 of 200 episodes for a net −1 (task 5: 7 → 0, task 6: 6 → 14).

**Long result (2026-10-23, impulse_noise-s5 + clean, n = 200 paired):** output in `results/step7_long.txt`. Clean baseline is the n50 run's episodes 0–19 per task.

| Config | Condition | SR | Δ | Discordant | p | Lag |
|---|---|---|---|---|---|---|
| pix-med3 | clean | 92.0 | −1.0 | 9 / 7 | 0.80 | +16 |
| pix-smed3 | clean | 94.5 | +1.5 | 4 / 7 | 0.55 | +2 |
| pix-med3 | impulse_noise | 56.5 | +23.5 | 16 / 63 | 9e-8 | +1 |
| pix-smed3 | impulse_noise | 93.5 | +60.5 | 3 / 124 | 4e-33 | −18 |

pix-smed3 vs. pix-med3 on impulse_noise: +37.0 (6 / 80, p = 1e-17).

- **The spatial median closes the Long impulse gap** (93.5 vs. 93.0 clean). Four tasks go from 0–1 of 20 to 18–20 (0, 1, 4, 7), well beyond the ≈ 9-episode chance swings seen on Spatial.
- **Temporal median helps on Long but is dominated.** +23.5 is significant, but it recovers the same share of the headroom as on Spatial (39% vs. 34%), so it is the same per-frame denoising effect on a larger gap, not a horizon benefit ([analysis.md](analysis.md)).
- **Long tolerates med3's lag on clean, Spatial doesn't (unexplained).** The lag is ≈ 7% of the median successful episode on both suites and both step limits are ≈ 2.2× that median, so budget slack doesn't explain it.
- Long E0 isn't reported: these jobs saved full gates for only 2 episodes, and the Long baseline has no n20 clean job to pair with.

**Extra runs (2026-10-28, Spatial, n = 200 paired):** output in `results/step7_extra.txt`. Two questions: does the spatial median help on noise other than impulse, and does StableVLA's training still add robustness once the input is filtered? VLA-Adapter Pro's clean baseline is the n50 run's episodes 0–19 per task (99.5).

| Model | Condition | Config | SR | Δ | Discordant | p | Lag |
|---|---|---|---|---|---|---|---|
| StableVLA | gaussian_noise | baseline (vs. clean 98.0) | 74.5 | −23.5 | 48 / 1 | 2e-13 | +6 |
| StableVLA | gaussian_noise | pix-smed3 | 73.5 | −1.0 | 22 / 20 | 0.88 | 0 |
| VLA-Adapter Pro | impulse_noise | pix-smed3 (vs. 36.5) | 96.5 | +60.0 | 2 / 122 | 7e-34 | −7 |
| VLA-Adapter Pro + pix-smed3 vs. StableVLA + pix-smed3 | impulse_noise | | 96.5 vs. 98.5 | −2.0 | 7 / 3 | 0.34 | −1 |

- **The median only fixes impulse noise.** Likely because gaussian noise perturbs every pixel, so there are no outliers for a 3×3 median to drop (not measured). Gaussian failures concentrate in tasks 1, 5 and 9 (11, 7 and 6 of 20).
- **StableVLA's training is redundant once impulse noise is filtered.** With the median, VLA-Adapter Pro goes from 36.5 to 96.5 and lands within 3 points of its own clean run (99.5, p = 0.07), indistinguishable from StableVLA + median. Together with the fixed-gate null, neither the adaptive gate nor StableVLA's training does robustness work that a training-free filter doesn't do on this corruption.
- Our gaussian baseline reproduces the paper (74.5 vs. 74.0, Table 6).
- Not tested: whether StableVLA's training matters where no filter works. Unfiltered, the paper has StableVLA ahead on Spatial s5 gaussian noise (74.0 vs. 32.4) and defocus (65.0 vs. 6.6) (Tables 6–7).

---

**Gaussian blur (2026-11-17, Spatial, n = 200 paired, `--pixel_gaussian_blur 2.0`):** the matched filter for gaussian_noise, picked offline as the best PSNR among Gaussian blur σ ∈ {1, 1.5, 2, 3}, 3×3/5×5 median, NL-means and bilateral (σ = 2: 10.5 → 21.4 dB on 6 decoded rollout frames). gaussian_noise-s5 75.5 vs. 74.5 (26 / 28, p = 0.89); clean 96.5 vs. 98.0 (4 / 1, p = 0.38), slowdown +2 steps.
- **Why it's null:** imagecorruptions adds σ = 0.38 noise then clips to [0, 1], pulling dark pixels up (+25 levels for clean < 0.2) and bright ones down. The noise-averaged frame keeps 77% of clean contrast (std 54.6 → 42.3 levels), and this loss is deterministic. After the blur, 64% of the remaining noise error is fixed across 32 draws, vs. 6% after smed3 on impulse. Gaussian s5 is effectively a fixed corruption once denoised, like defocus.
- Offline only, on mp4-decoded frames; gate E0 not computed (logs stayed on VERNE).

## StableVLA paper: claims vs. our measurements

Source: arXiv 2605.18287. Per-corruption numbers are from Appendix C.2, Table 6 (StableVLA) and Table 7 (VLA-Adapter Pro), PDF pp. 19–20; ablations from Table 3; checked against the PDF 2026-10-29.

| Topic | Paper | Ours |
|---|---|---|
| Training on corruption | None; only mild crop + color-jitter augmentation (Sec. 4.1.1) | — |
| How the gate gives robustness | Noise channels have low covariance with semantic clusters, so their gate values go "near zero" (App. A); asserted, not measured | Openness changes +0.1% under corruption, and ≈ 90% of the gate error is a fixed shift (Step 5). The gate doesn't close on noise in aggregate; corruption changes which channels pass. A constant gate does as well as the adaptive one (Step 7, Round C). |
| Gate behavior over time | Not discussed | Cutting flicker 8× (gate EMA) changes nothing (Step 6) |
| Where it helps | Most on noise (Object impulse s5: 62.8 vs. 0.0); least on blur (Gaussian blur s5: Object 2.4, Long 2.8; motion blur Long 1.0); JPEG barely hurts either model | Defocus moves the gate as much as noise (E0 2.6e-2 vs. 2.3e-2) and leaves 68% success vs. 80.5% (Steps 4–5) |
| Ablations (corrupted LIBERO avg) | Full method 79.1, gated branch only 76.0, softmax gate 62.8 | — |
| Not ablated | λ, p_drop, τ, head count, a fixed (input-independent) gate | Fixed gate (clean-mean σ(G)): null on clean, impulse_noise and defocus_blur (Step 7, Round C) |
| Baselines compared | Robust VLA methods only | A 3×3 spatial median on StableVLA reaches clean success under impulse s5 (Spatial 98.5, Long 93.5); on VLA-Adapter Pro it gives 96.5, matching StableVLA + median (Step 7) |
| Per-corruption s5 baselines | Spatial impulse 80.8, defocus 65.0; Long impulse 30.2; VLA-Adapter Pro 38.0 / 2.6 | 80.5, 68.0; 33.0; 36.5 / 1.0 (Step 4) |

Takeaways for the write-up:
- The paper doesn't measure the gate. Our Step 5 measurements don't show it closing on noise. Caveat: openness is an average over all entries, so some entries could close while others open.
- The paper's VLA-Adapter and StableVLA are separately trained, so its robustness gain could come from training (pathway dropout p_drop = 0.3 on Spatial, the gated branch's features) rather than from the gate adapting to each frame at inference. The fixed-gate test settles it for inference: a constant gate is as robust as the adaptive one. On impulse noise the training gain is also redundant: with a 3×3 median, VLA-Adapter Pro matches StableVLA (96.5 vs. 98.5, p = 0.34).
- The temporal angle is new: the paper has no frame-to-frame analysis.

---

## Why temporal smoothing doesn't help (synthesis)

Each averaging location fails for its own reason:

| Location | Result | Why |
|---|---|---|
| IB gate (Step 6) | Null | The gate's corruption error is ≈ 90% a fixed shift (Step 5); averaging over time removes only the ≈ 10% that flickers, and cutting flicker 8× changes nothing. |
| Projector features (Step 7) | Collapse (5.5%) | Averaging every token over 32 env steps hands the policy a lagged scene; stale features are fatal. |
| Pixels, 8 steps apart (Step 7) | Collapse (0.5%) | Same staleness, applied to the input. |
| Pixels, mean, 1 step apart (Step 7) | k = 2 null, k = 4 −11 | Shrinks the gate shift (E0 −12 / −25%) but adds motion lag: k = 4 loses 7.5 points even on clean, most of its impulse loss. The mean also spreads sparse speckle into dense low-contrast noise. |
| Pixels, median, 1 step apart (Step 7) | Spatial +6 (n.s.), Long +23.5 | The right filter for impulse noise (≈ 27% → 10% of values wrong), but 2 steps of lag cost 4.5 points on clean Spatial. |
| Pixels, spatial median, no window (control) | Spatial +18, Long +60.5, to clean success | Denoises better than the temporal median with no lag; beats it by 12 and 37 points. |
| IB gate, fixed (Round C) | Null | Removes all of the gate's corruption error and changes nothing: the gate isn't on the path from corruption to failure. |
| Any location, fixed corruption (Step 7) | Null | A corruption that is identical every frame can't be averaged away, and a median doesn't deblur: no pixel filter changes E0 on defocus, and no config moves success. |

Common thread: temporal averaging trades noise removal against staleness. The policy tolerates almost no staleness in what it sees (3 env steps of lag cost 7.5 points on clean) but complete staleness in the gate (a constant gate is harmless). The only temporal filter that helps does so by denoising each frame, which a single-frame filter does better. No temporal method helps more on Long than its larger headroom predicts ([analysis.md](analysis.md)).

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
- **Long-horizon gain.** TTF's largest gain is on Long (+5.5 for OpenVLA, +3.0 for VLA-Cache), which fits the idea that temporal context matters more over long horizons. These are unpaired at n = 200, so +5.5 is ≈ 1.1 SE of the difference. In our corrupted setting, temporal median gains more points on Long but the same share of the headroom as on Spatial, so we see no horizon-specific temporal benefit.
- **Takeaway for the write-up:** temporal reuse can help when it is selective (only static, unattended patches) and frequently refreshed. It doesn't address per-frame corruption: resampled noise defeats change detection, and fixed corruption is the same in every frame.
