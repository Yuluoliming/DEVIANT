# DEVIANT Revision 2 compute report

## Flips and coverage

| Mass | Denominator | R5 tracks [%] | BDT flips [%] | ParT flips [%] |
|---|---|---:|---:|---:|
| 40 | all_tracks | 6.40 | 6.24 | 6.95 |
| 40 | truth_matched_only | 11.80 | 8.39 | 9.06 |
| 15 | all_tracks | 15.78 | 17.81 | 15.30 |
| 15 | truth_matched_only | 28.76 | 24.69 | 20.73 |

| Signal and tagger | Net coefficient, all | Hard-displaced net share [%] | R5 net share [%] | Soft coefficient | R5 grid range [%] | Control SD [pp] | Signal event SD [pp] |
|---|---:|---:|---:|---:|---|---:|---:|
| 40 lgbm | 114.33 | 25.96 | 7.00 | -3.33 | 5.74–6.74 | 0.077 | 0.264 |
| 40 part | 116.47 | 25.46 | 7.22 | +2.12 | 6.40–7.26 | 0.073 | 0.261 |
| 15 lgbm | 137.15 | 39.84 | 22.20 | -5.31 | 16.57–19.12 | 0.140 | 0.898 |
| 15 part | 144.35 | 41.32 | 17.02 | +0.96 | 14.21–16.61 | 0.131 | 0.702 |

| Mass and view | R5 flip share, BDT / ParT [%] | R1 kinematic screen, share of all flips [%] |
|---|---|---|
| 40 all | 6.24 / 6.95 | 5.64 / 4.40 |
| 40 ct10 | 3.09 / 3.36 | 8.45 / 7.02 |
| 40 ct100 | 9.45 / 9.87 | 2.78 / 2.27 |
| 15 all | 17.81 / 15.30 | 7.00 / 5.93 |
| 15 ct10 | 15.62 / 14.03 | 11.46 / 9.74 |
| 15 ct100 | 19.86 / 16.27 | 2.83 / 2.99 |


## Equal-width inner-radius sidebands

| Radius [cm] | Window | Sidebands | Signal | S/B | Effective width [MeV] |
|---|---:|---:|---:|---:|---:|
| 0.5-1.5 | 270 | 75 | 195 | 2.60 | 5.91 |
| 1.5-3.0 | 422 | 60 | 362 | 6.03 | 5.10 |
| 3.0-4.4 | 332 | 28 | 304 | 10.86 | 6.29 |
| 4.4-7.3 | 475 | 28 | 447 | 15.96 | 6.65 |

## Holdout and high-pT profile

| Class | Tasks | RMS | Effective degrees of freedom | MVN 68% | MVN 95% | Upper-tail p |
|---|---:|---:|---:|---|---|---:|
| inner | 16 | 0.792 | 12.02 | 0.781–1.178 | 0.620–1.399 | 0.825 |
| pt | 5 | 1.122 | 4.31 | 0.624–1.268 | 0.397–1.655 | 0.274 |
| logo_tasks | 9 | 0.848 | 2.63 | 0.590–1.276 | 0.410–1.846 | 0.509 |

The independent high-pT slope is 0.3794. Profile intervals for Δχ² of 1 and 4 are 0.222–0.543 and 0.071–0.714.
Additive leg slope gamma*max(0,ln(pT/4 GeV)); p4 spatial map and reference beta1 held fixed. Per-kB reference pair factor recomputed for gamma. Profile includes unity pin constraints.

| Model | RMS (Y−P)/P [%] | RMS excluding task 5 [%] | Median abs (Y−P)/P [%] | RMS (Y−P)/Y [%] |
|---|---:|---:|---:|---:|
| model_sat | 60.08 | 20.17 | 17.14 | 26.23 |
| none | 26.12 | 22.32 | 17.42 | 19.78 |

Revision 1 post-hoc reference rescaling of the existing predictions.

## Disjoint Z control

| Mode | Tagger | Z minus non-Z [pp] | Bootstrap SD [pp] |
|---|---|---:|---:|
| A | lgbm_joint_B | -10.73 | 15.08 |
| A | part_joint_B | -10.55 | 14.33 |
| B | lgbm_joint_B | -12.11 | 5.94 |
| B | part_joint_B | -12.03 | 6.34 |

| Sparse non-Z shift relative to full non-Z | Tagger | Mean [pp] | SD [pp] | q16 / q50 / q84 [pp] | Exceedances |
|---|---|---:|---:|---|---:|
| B | lgbm_joint_B | -12.09 | 6.24 | -16.70 / -11.40 / -6.00 | 10/25 |
| B | part_joint_B | -11.89 | 6.55 | -16.68 / -11.04 / -5.73 | 10/25 |
| f_only | lgbm_joint_B | -11.80 | 1.04 | -12.64 / -11.82 / -10.55 | 14/25 |
| f_only | part_joint_B | -11.17 | 0.95 | -11.82 / -11.37 / -10.03 | 6/25 |

The f-only Z minus non-Z shifts are -11.05 pp (BDT) and -10.69 pp (ParT). The downsample gap-2 mean-s shift is -0.0238 with SD 0.0332.
Candidate-level sampling without replacement separately in data and MC. Kinematic composition is that of the non-Z parent.

## Paired track-loss response and fitted correlation

| Mass | Working point | Tagger | ΔL [pp] | Salt SE | Event SD | Total SD | ΔL / SD |
|---|---|---|---:|---:|---:|---:|---:|
| 40 | 60% | lgbm_joint | +0.056 | 0.043 | 0.046 | 0.064 | +0.87 |
| 40 | 60% | part_joint | +0.036 | 0.041 | 0.039 | 0.056 | +0.64 |
| 40 | 70% | lgbm_joint | +0.136 | 0.035 | 0.038 | 0.052 | +2.64 |
| 40 | 70% | part_joint | +0.080 | 0.029 | 0.036 | 0.047 | +1.71 |
| 15 | 60% | lgbm_joint | -0.013 | 0.070 | 0.078 | 0.105 | -0.12 |
| 15 | 60% | part_joint | +0.057 | 0.058 | 0.070 | 0.091 | +0.62 |
| 15 | 70% | lgbm_joint | +0.185 | 0.051 | 0.070 | 0.087 | +2.13 |
| 15 | 70% | part_joint | +0.181 | 0.046 | 0.062 | 0.077 | +2.34 |

| Physical rho | Fit mixture | A BDT Δ [pp] | A ParT Δ [pp] | B BDT Δ [pp] | B ParT Δ [pp] |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.00000 | -0.003 | +0.000 | -0.011 | -0.007 |
| 0.2 | 0.22727 | -0.006 | +0.005 | -0.006 | -0.006 |
| 0.35 | 0.38781 | +0.025 | +0.036 | +0.025 | +0.045 |
| 0.5 | 0.54054 | -0.025 | +0.023 | -0.050 | +0.013 |
| 0.7 | 0.73298 | +0.017 | +0.045 | +0.017 | +0.038 |
| 0.85 | 0.86957 | +0.054 | +0.076 | +0.032 | +0.056 |
| 1.0 | 1.00000 | +0.072 | +0.097 | +0.072 | +0.100 |

| Mode | Tagger | Frozen envelope [pp] | Clipped refit envelope [pp] | Difference [pp] |
|---|---|---:|---:|---:|
| A | lgbm_joint_B | 0.654 | 0.730 | +0.076 |
| A | part_joint_B | 0.686 | 0.783 | +0.097 |
| B | lgbm_joint_B | 0.913 | 0.997 | +0.083 |
| B | part_joint_B | 0.647 | 0.754 | +0.107 |

## R5 uncertainty budget and toy families

| Mass | Tagger | Local up / down [pp] | Local + global scale up / down [pp] | Original upper [pp] | Original scale square share |
|---|---|---:|---:|---:|---:|
| 40 | lgbm_joint_B | 0.44 / 0.44 | 3.47 / 3.47 | 3.57 | 93.7% |
| 40 | part_joint_B | 0.46 / 0.46 | 3.26 / 3.26 | 3.31 | 95.4% |
| 15 | lgbm_joint_B | 2.10 / 2.27 | 3.78 / 3.88 | 3.95 | 66.7% |
| 15 | part_joint_B | 2.14 / 2.19 | 4.07 / 4.10 | 4.17 | 72.3% |

| Tagger | Family | Mode | Mean residual [pp] | RMS [pp] | Mean half-width 68% / 95% [pp] | Coverage 68% / 95% |
|---|---|---|---:|---:|---|---|
| lgbm_joint_B | F1_step | A | -4.69 | 6.26 | 7.18 / 15.20 | 77.5% / 97.5% |
| lgbm_joint_B | F1_step | B | -1.98 | 3.13 | 2.87 / 6.08 | 65.0% / 97.5% |
| lgbm_joint_B | F1_step | none | +0.16 | 3.70 | 0.27 / 0.54 | 0.0% / 0.0% |
| lgbm_joint_B | F1_step | none_same_width_as_A | +0.16 | 3.70 | 7.18 / 15.20 | 92.5% / 100.0% |
| lgbm_joint_B | F2_layers | A | -3.83 | 5.24 | 7.05 / 14.89 | 80.0% / 100.0% |
| lgbm_joint_B | F2_layers | B | -1.23 | 2.03 | 3.01 / 6.38 | 90.0% / 100.0% |
| lgbm_joint_B | F2_layers | none | +0.47 | 1.14 | 0.27 / 0.54 | 12.5% / 22.5% |
| lgbm_joint_B | F2_layers | none_same_width_as_A | +0.47 | 1.14 | 7.05 / 14.89 | 100.0% / 100.0% |
| lgbm_joint_B | F3_pt | A | -1.87 | 5.25 | 7.23 / 15.30 | 80.0% / 100.0% |
| lgbm_joint_B | F3_pt | B | +0.88 | 4.28 | 3.03 / 6.43 | 40.0% / 87.5% |
| lgbm_joint_B | F3_pt | none | +2.79 | 5.30 | 0.27 / 0.54 | 0.0% / 2.5% |
| lgbm_joint_B | F3_pt | none_same_width_as_A | +2.79 | 5.30 | 7.23 / 15.30 | 82.5% / 100.0% |
| lgbm_joint_B | F4_blocks | A | -3.00 | 4.89 | 7.02 / 14.83 | 82.5% / 100.0% |
| lgbm_joint_B | F4_blocks | B | -1.00 | 2.01 | 2.86 / 6.06 | 82.5% / 100.0% |
| lgbm_joint_B | F4_blocks | none | +0.10 | 0.12 | 0.27 / 0.54 | 97.5% / 100.0% |
| lgbm_joint_B | F4_blocks | none_same_width_as_A | +0.10 | 0.12 | 7.02 / 14.83 | 100.0% / 100.0% |
| lgbm_joint_B | F5_corr_extra | A | -4.32 | 5.40 | 7.04 / 14.86 | 80.0% / 100.0% |
| lgbm_joint_B | F5_corr_extra | B | -1.00 | 1.76 | 2.88 / 6.08 | 87.5% / 100.0% |
| lgbm_joint_B | F5_corr_extra | none | +2.13 | 2.20 | 0.27 / 0.54 | 0.0% / 0.0% |
| lgbm_joint_B | F5_corr_extra | none_same_width_as_A | +2.13 | 2.20 | 7.04 / 14.86 | 100.0% / 100.0% |
| lgbm_joint_B | F6_inner_flat | A | -4.90 | 5.86 | 7.10 / 15.00 | 72.5% / 100.0% |
| lgbm_joint_B | F6_inner_flat | B | -1.51 | 2.60 | 2.96 / 6.27 | 70.0% / 95.0% |
| lgbm_joint_B | F6_inner_flat | none | +0.57 | 2.86 | 0.27 / 0.54 | 0.0% / 0.0% |
| lgbm_joint_B | F6_inner_flat | none_same_width_as_A | +0.57 | 2.86 | 7.10 / 15.00 | 100.0% / 100.0% |
| part_joint_B | F1_step | A | -3.94 | 5.52 | 6.46 / 13.64 | 77.5% / 100.0% |
| part_joint_B | F1_step | B | -1.88 | 3.15 | 2.92 / 6.20 | 67.5% / 95.0% |
| part_joint_B | F1_step | none | +0.14 | 3.80 | 0.23 / 0.45 | 0.0% / 0.0% |
| part_joint_B | F1_step | none_same_width_as_A | +0.14 | 3.80 | 6.46 / 13.64 | 90.0% / 100.0% |
| part_joint_B | F2_layers | A | -3.17 | 4.42 | 6.36 / 13.41 | 82.5% / 100.0% |
| part_joint_B | F2_layers | B | -1.24 | 2.01 | 3.03 / 6.43 | 90.0% / 100.0% |
| part_joint_B | F2_layers | none | +0.33 | 0.98 | 0.23 / 0.45 | 15.0% / 25.0% |
| part_joint_B | F2_layers | none_same_width_as_A | +0.33 | 0.98 | 6.36 / 13.41 | 100.0% / 100.0% |
| part_joint_B | F3_pt | A | -1.44 | 4.68 | 6.52 / 13.79 | 82.5% / 100.0% |
| part_joint_B | F3_pt | B | +0.65 | 3.93 | 3.07 / 6.53 | 55.0% / 87.5% |
| part_joint_B | F3_pt | none | +2.42 | 4.80 | 0.23 / 0.45 | 0.0% / 0.0% |
| part_joint_B | F3_pt | none_same_width_as_A | +2.42 | 4.80 | 6.52 / 13.79 | 85.0% / 100.0% |
| part_joint_B | F4_blocks | A | -2.39 | 4.12 | 6.28 / 13.24 | 87.5% / 100.0% |
| part_joint_B | F4_blocks | B | -0.88 | 1.98 | 2.88 / 6.10 | 85.0% / 100.0% |
| part_joint_B | F4_blocks | none | +0.09 | 0.11 | 0.23 / 0.45 | 92.5% / 100.0% |
| part_joint_B | F4_blocks | none_same_width_as_A | +0.09 | 0.11 | 6.28 / 13.24 | 100.0% / 100.0% |
| part_joint_B | F5_corr_extra | A | -4.22 | 5.13 | 6.38 / 13.45 | 75.0% / 100.0% |
| part_joint_B | F5_corr_extra | B | -1.70 | 2.25 | 2.93 / 6.22 | 75.0% / 100.0% |
| part_joint_B | F5_corr_extra | none | +1.35 | 1.47 | 0.23 / 0.45 | 0.0% / 5.0% |
| part_joint_B | F5_corr_extra | none_same_width_as_A | +1.35 | 1.47 | 6.38 / 13.45 | 100.0% / 100.0% |
| part_joint_B | F6_inner_flat | A | -4.03 | 4.92 | 6.45 / 13.61 | 80.0% / 100.0% |
| part_joint_B | F6_inner_flat | B | -1.41 | 2.54 | 3.00 / 6.36 | 72.5% / 95.0% |
| part_joint_B | F6_inner_flat | none | +0.54 | 2.87 | 0.23 / 0.45 | 0.0% / 0.0% |
| part_joint_B | F6_inner_flat | none_same_width_as_A | +0.54 | 2.87 | 6.45 / 13.61 | 100.0% / 100.0% |
