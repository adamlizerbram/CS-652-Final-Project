# Analysis

Cross-run statistics behind the paper's numbers. StableVLA, severity 5, 20 episodes per task (n = 200 per suite), paired on (task, episode). Clean baselines: Spatial clean n20; Long clean n50 episodes 0–19 per task (deterministic, so identical to an n20 run). p is exact McNemar. Lag = median extra env steps on episodes both runs solve, variant − baseline.

Configs: baseline = no intervention; gate-fixed = gate replaced by its clean mean; gema-k4 = gate EMA, k = 4; ib-off = IB branch removed; fema-k4 = projector-output EMA, k = 4; pix-k2 / pix-k4 = per-pixel mean of the last 2 / 4 frames; pix-k4-s8 = mean of the frames at the last 4 model calls; pix-med3 = per-pixel median of the last 3 frames; pix-smed3 = 3×3 spatial median of the current frame; pix-gblur2 = Gaussian blur, σ = 2.

VLA-Adapter Pro rows use its n50 clean run's episodes 0–19 per task (99.5) as clean for both its configs.

## 1. Robustness gap and horizon

Gap Δ = SR_clean − SR_corrupted, each config against its own clean run. Gap closed = (Δ_base − Δ_config) / Δ_base. SE is from per-episode differences d = (clean_b − corr_b) − (clean_v − corr_v); DiD SE combines the two suites as independent.

| Suite | Corruption | Config | Clean | Corrupted | Gap Δ | Gap reduction | Closed |
|---|---|---|---|---|---|---|---|
| Spatial | impulse | baseline | 98.0 | 80.5 | 17.5 | | |
| Spatial | impulse | pix-med3 | 93.5 | 86.5 | 7.0 | +10.5 ± 3.5 | 60% |
| Spatial | impulse | pix-smed3 | 98.5 | 98.5 | 0.0 | +17.5 ± 2.9 | 100% |
| Spatial | impulse | gate-fixed | 98.5 | 78.5 | 20.0 | −2.5 ± 3.0 | — |
| Spatial | impulse | gema-k4 | 98.5 | 78.0 | 20.5 | −3.0 ± 2.9 | — |
| Spatial | impulse | ib-off | 98.0 | 82.5 | 15.5 | +2.0 ± 3.1 | 11% |
| Long | impulse | baseline | 93.0 | 33.0 | 60.0 | | |
| Long | impulse | pix-med3 | 92.0 | 56.5 | 35.5 | +24.5 ± 4.3 | 41% |
| Long | impulse | pix-smed3 | 94.5 | 93.5 | 1.0 | +59.0 ± 4.2 | 98% |
| Spatial | defocus | baseline | 98.0 | 68.0 | 30.0 | | |
| Spatial | defocus | pix-med3 | 93.5 | 67.0 | 26.5 | +3.5 ± 4.1 | 12% |
| Spatial | defocus | pix-smed3 | 98.5 | 64.5 | 34.0 | −4.0 ± 2.9 | — |
| Spatial | defocus | gate-fixed | 98.5 | 69.5 | 29.0 | +1.0 ± 3.1 | — |
| Spatial | defocus | gema-k4 | 98.5 | 66.0 | 32.5 | −2.5 ± 3.0 | — |
| Spatial | gaussian | baseline | 98.0 | 74.5 | 23.5 | | |
| Spatial | gaussian | pix-smed3 | 98.5 | 73.5 | 25.0 | −1.5 ± 3.2 | — |
| Spatial | gaussian | pix-gblur2 | 96.5 | 75.5 | 21.0 | +2.5 ± 3.8 | 11% |
| Spatial | impulse | VLA-Adapter Pro | 99.5 | 36.5 | 63.0 | | |
| Spatial | impulse | VLA-Adapter Pro + pix-smed3 | 99.5 | 96.5 | 3.0 | +60.0 ± 3.6 | 95% |

DiD = gap reduction on Long − gap reduction on Spatial (impulse):

| Config | DiD | 95% CI | Share of gap closed, Long vs. Spatial |
|---|---|---|---|
| pix-med3 | +14.0 ± 5.5 | +3.2 to +24.8 | 41% vs. 60% |
| pix-smed3 | +41.5 ± 5.1 | +31.5 to +51.5 | 98% vs. 100% |

- **Positive DiD here measures headroom, not a horizon effect.** Long's gap is 3.4× Spatial's, so any fix that closes a fixed share of the gap scores DiD > 0. smed3 closes all of it on both suites. med3 closes a *smaller* share on Long.
- **On corrupted success alone, med3 recovers the same share on both suites:** +6.0 of 17.5 points of headroom on Spatial (34%), +23.5 of 60.0 on Long (39%). Its Spatial gap reduction (60%) is inflated by its own clean loss (−4.5), which shrinks the gap without helping corrupted episodes.
- **No temporal method has a horizon-specific benefit.** A DiD > 0 test for temporal context comes out as headroom times a constant per-frame denoising effect.
- **Gate-side changes leave the gap unchanged.** The gate EMA, the fixed gate and removing the IB branch (ib-off) all stay within one SE of zero gap reduction.
- **The median closes the impulse gap for either model.** VLA-Adapter Pro + smed3 closes 95% of a 63-point gap and matches StableVLA + smed3 (96.5 vs. 98.5, 7 / 3 discordant, p = 0.34). On gaussian noise neither the median nor a Gaussian blur (σ = 2) closes any of the gap.
- **Impulse noise also slows the policy, and denoising undoes it.** Baseline corrupted episodes that succeed run +3 (Spatial) and +28 (Long) steps longer than clean; smed3 is faster than the corrupted baseline by 2 and 18 steps.

## 2. Clean regression and lag

| Config | Window span (env steps) | Spatial clean Δ | p | Lag | Long clean Δ | p | Lag |
|---|---|---|---|---|---|---|---|
| gate-fixed | — (constant gate) | +0.5 | 1 | 0 | | | |
| gema-k4 | gate EMA over calls | +0.5 | 1 | 0 | | | |
| ib-off | — (IB branch removed) | 0.0 | 1 | 0 | | | |
| pix-gblur2 | 0 | −1.5 | 0.38 | +2 | | | |
| pix-smed3 | 0 | +0.5 | 1 | +1 | +1.5 | 0.55 | +2 |
| pix-k2 | 1 | 0.0 | 1 | +3 | | | |
| pix-med3 | 2 | −4.5 | 0.004 | +7 | −1.0 | 0.80 | +16 |
| pix-k4 | 3 | −7.5 | 3e-4 | +9 | | | |

- **Clean cost grows with the pixel window's span:** 0 or 1 env step is free, 2 steps cost 4.5 points, 3 steps cost 7.5. Changes to the gate cost nothing at any staleness.
- **Long tolerates med3's lag on clean, Spatial doesn't (unexplained).** The lag is ≈ 7% of the median successful episode on both suites (+7 of 98 steps, +16 of 241), and both step limits are ≈ 2.2× that median, so budget slack doesn't explain it. The Spatial loss sits in three tasks (1: 20 → 16, 5: 20 → 17, 0: 20 → 18); with p = 0.004 it is real but misses the Bonferroni threshold (Section 4).
- **Pixel window sweep on impulse (Spatial):** mean k = 2 +2.0, mean k = 4 −11.0, mean k = 4 stride 8 −80.0, median k = 3 +6.0, spatial median 3×3 +18.0. Every temporal window pays lag; only the no-window filter is free.

## 3. Gate error vs. success

E0 = mean squared first-call gate error vs. the matching clean run (pixel configs vs. their own clean run). Spatial, 200 episodes unless noted. The fixed gate's E0 is 0 by construction: its gate is identical under clean and corrupted input.

| Condition | Config | E0 | E0 vs. baseline | SR | Δ |
|---|---|---|---|---|---|
| impulse | baseline | 2.29e-2 | | 80.5 | |
| impulse | gate-fixed | 0 | −100% | 78.5 | −2.0 |
| impulse | pix-smed3 | 1.20e-2 | −48% | 98.5 | +18.0 |
| impulse | pix-k4 | 1.71e-2 | −25% | 69.5 | −11.0 |
| impulse | pix-med3 | 1.75e-2 | −24% | 86.5 | +6.0 |
| impulse | pix-k2 | 2.01e-2 | −12% | 82.5 | +2.0 |
| impulse | pix-k4-s8 | 2.34e-2 | +2% | 0.5 | −80.0 |
| defocus | baseline | 2.61e-2 | | 68.0 | |
| defocus | gate-fixed | 0 | −100% | 69.5 | +1.5 |
| defocus | pix-smed3 | 2.60e-2 | 0% | 64.5 | −3.5 |
| defocus | pix-med3 | 2.63e-2 | +1% | 67.0 | −1.0 |
| defocus | pix-k2 | 2.61e-2 | 0% | 67.5 | −0.5 |

- **Gate error is a symptom, not the cause.** Removing all of it (fixed gate) changes nothing on either corruption. smed3 leaves half of it (E0 1.20e-2, still 0.9× a clean call-to-call change) and reaches clean success. What decides success is whether the features the gate passes are corrupted, not which channels it selects.
- **E0 tracks how much a pixel filter denoises, not success.** Among pixel filters, E0 orders the denoising (smed3 < med3 ≈ k4 < k2) and is flat on defocus, where no filter denoises. It is blind to lag (pix-k4 and med3 have equal E0, 69.5 vs. 86.5 SR) and measured on the static first frame.
- Long E0 is omitted: the Long jobs saved full gates for only 2 episodes and the Long baseline has no n20 clean job to pair with.

## 4. Multiple comparisons

33 paired comparisons (29 variant vs. baseline, smed3 vs. med3 on both suites, and StableVLA vs. VLA-Adapter Pro under impulse noise with smed3 and with ib-off). Bonferroni threshold 0.05 / 33 ≈ 0.0015.

| Passes | Comparison | p |
|---|---|---|
| Yes | VLA-Adapter Pro Spatial impulse pix-smed3 (+60.0) | 7e-34 |
| Yes | Long impulse pix-smed3 (+60.5) | 4e-33 |
| Yes | Spatial impulse pix-k4-s8 (−80.0), fema-k4 (−75.0) | 1e-48, 1e-45 |
| Yes | Spatial impulse StableVLA ib-off vs. VLA-Adapter Pro (+46.0) | 5e-19 |
| Yes | Long impulse smed3 vs. med3 (+37.0) | 1e-17 |
| Yes | Spatial impulse pix-smed3 (+18.0) | 1.5e-9 |
| Yes | Long impulse pix-med3 (+23.5) | 9e-8 |
| Yes | Spatial impulse smed3 vs. med3 (+12.0) | 3e-6 |
| Yes | Spatial clean pix-k4 (−7.5) | 3e-4 |
| No | Spatial clean pix-med3 (−4.5) | 0.004 |
| No | Spatial impulse pix-k4 (−11.0) | 0.006 |
| No | Spatial impulse pix-med3 (+6.0) | 0.088 |
| No | All gate-side configs (gema-k4, gate-fixed, ib-off) on every condition; every defocus config; pix-k2 everywhere; Long clean; gaussian pix-smed3 and pix-gblur2; clean pix-gblur2 (0.38); StableVLA vs. VLA-Adapter Pro under smed3 | ≥ 0.29 |

Of the two near misses, pix-k4 impulse is backed by pix-k4's significant clean loss, and med3 clean fits the same lag-cost trend (Section 2).

## 5. Stochastic vs. deterministic corruption

| | impulse_noise (resampled) | gaussian_noise (resampled) | defocus_blur (fixed) |
|---|---|---|---|
| Baseline SR (Spatial) | 80.5 | 74.5 | 68.0 |
| Gate error that flickers | ≤ 11% | ≤ 8% (20 episodes) | ≤ 2% |
| Best fix | pix-smed3 +18.0 (to clean) | none (pix-smed3 −1.0, pix-gblur2 +1.0) | none (all within −3.5 to +1.5) |
| Pixel filters' E0 change | −12% to −48% | not measured | 0% |
| Gate-side fixes | null (incl. ib-off) | not run | null |

Per-frame denoising closes the impulse gap completely; nothing tested touches gaussian noise or the fixed blur. What matters is whether a filter matches the noise, not resampled vs. fixed. Defocus is the remaining s5 gap on Spatial (30 points).
