# DEVIANT Revision 6 diagnostics

Entries with two values give BDT / ParT. Flips are signed-weight shares in percent. Signal-score shifts and their spreads are in percentage points (pp).

## Occupancy and the R5 kinematic bound

The 582,191 saved control candidates include 506,625 in the signal window or sidebands. All 192 2D and 2,112 3D cells agree with the frozen arrays. The joint gate retains 748 cells. The 3D gate alone retains 771 cells.

| Control legs in R5 | Signal window | Sideband | Net | Cells with net ≥10 |
|---|---:|---:|---:|---:|
| u > 1 | 7,870 | 1,182 | 6,688 | 91 |
| u > 1.10 | 813 | 622 | 191 | 6 |

The R5 control net over all u is 632,047. The requested cross-check counts of 813 window legs, 622 sideband legs, and six cells correspond to the 1.10 threshold.

| Mass [GeV] | Mask | Tracks | Weighted tracks [%] | All-sample flips [%] | Share of R5 flips [%] | Event-cluster SD [pp] |
|---:|---|---:|---:|---:|---:|---:|
| 40 | R5 | 7,906 | 6.40 | 6.24 / 6.95 | 100.00 / 100.00 | 0.264 / 0.261 |
| 40 | R5 with u ≤ 1 | 5,677 | 4.60 | 4.26 / 4.71 | 68.24 / 67.78 | 0.209 / 0.199 |
| 40 | R5 with u > 1 | 2,229 | 1.81 | 1.98 / 2.24 | 31.76 / 32.22 | 0.126 / 0.128 |
| 40 | R5 with u > 1.10 | 1,746 | 1.41 | 1.60 / 1.76 | 25.55 / 25.28 | 0.111 / 0.114 |
| 15 | R5 | 4,433 | 15.78 | 17.81 / 15.30 | 100.00 / 100.00 | 0.898 / 0.702 |
| 15 | R5 with u ≤ 1 | 3,420 | 12.18 | 12.34 / 10.57 | 69.29 / 69.11 | 0.718 / 0.561 |
| 15 | R5 with u > 1 | 1,013 | 3.60 | 5.47 / 4.72 | 30.71 / 30.89 | 0.426 / 0.337 |
| 15 | R5 with u > 1.10 | 780 | 2.76 | 4.29 / 3.88 | 24.07 / 25.35 | 0.340 / 0.306 |

At 40 GeV the 3D-only gate yields 6.26 / 6.95% of flips. The 4,460 R3 tracks comprise 2,948 outside the 2D grid, 383 in net 1–9 cells and 1,129 in cells with nonpositive net occupancy.

| 40 GeV subset | R5 flips [%] | R5 with u ≤ 1 [%] |
|---|---:|---:|
| Truth pT 1–4 GeV | 4.06 / 4.09 | 2.89 / 2.92 |
| Lifetime 10 mm | 3.09 / 3.36 | 2.04 / 2.21 |
| Lifetime 100 mm | 9.45 / 9.87 | 6.52 / 6.75 |

| R5 kinematics for the empirical maximum | Tracks above the cell maximum | Within-R5 flips [%] |
|---|---:|---:|
| Truth | 1,190/7,906 | 15.52 / 15.08 |
| Reconstructed | 1,169/7,933 | 14.72 / 14.45 |

The reconstructed check uses reconstructed momentum and impact parameter for both cell membership and u. Bisection of each original axis gives 4.71 / 5.22% of flips with the two thresholds set to ten and 5.00 / 5.56% with both set to five.

## Joint high-pT replacement at 40 GeV

The replayed R4 joint minimum has β₁ = 0.102405 and γ = 0.271160. Each scope uses the same spatial and density terms and couples its random numbers to the plateau.

| Scope | Tracks | Clips in scope | All clips | Salt 0 Δ [pp] | Eight-salt mean Δ [pp] | SD [pp] |
|---|---:|---:|---:|---:|---:|---:|
| R5 | 7,906 | 1,055 | 1,055 | +0.579 / +0.596 | +0.542 / +0.575 | 0.106 / 0.087 |
| R5 with u ≤ 1 | 5,677 | 696 | 696 | +0.298 / +0.363 | +0.312 / +0.332 | 0.058 / 0.062 |
| R5 with u ≤ 1.10 | 6,160 | 779 | 779 | +0.359 / +0.435 | +0.343 / +0.377 | 0.063 / 0.063 |
| R5 with u > 1 | 2,229 | 359 | 359 | +0.290 / +0.217 | +0.235 / +0.240 | 0.065 / 0.059 |
| R2 and R3 | 13,284 | 4,979 | 4,979 | +4.072 / +3.817 | +3.906 / +3.717 | 0.166 / 0.133 |
| All matched at 4.4 ≤ r < 25.5 cm | 21,190 | 6,034 | 6,034 | +4.680 / +4.434 | +4.435 / +4.290 | 0.194 / 0.093 |

## Removal-salt sensitivity

| Mass [GeV] | Switch | Salt 0 [pp] | Mean [pp] | SD [pp] | Mean SE [pp] | Positive |
|---:|---|---:|---:|---:|---:|---:|
| 40 | A/TT | +0.175 / -0.207 | +0.748 / +0.356 | 0.377 / 0.335 | 0.094 / 0.084 | 16/16 · 13/16 |
| 40 | TF | -0.339 / -0.389 | +0.313 / +0.155 | 0.337 / 0.306 | 0.084 / 0.077 | 13/16 · 11/16 |
| 40 | FT | -0.976 / -1.075 | -0.357 / -0.575 | 0.296 / 0.255 | 0.074 / 0.064 | 0/16 · 0/16 |
| 40 | B/FF | -1.476 / -1.250 | -0.786 / -0.779 | 0.263 / 0.230 | 0.066 / 0.058 | 0/16 · 0/16 |
| 40 | R5 local | -0.098 / -0.195 | -0.107 / -0.152 | 0.075 / 0.057 | 0.019 / 0.014 | 3/16 · 0/16 |
| 40 | A−B | +1.651 / +1.043 | +1.534 / +1.134 | 0.214 / 0.162 | 0.054 / 0.041 | 16/16 · 16/16 |
| 15 | A/TT | +0.202 / -0.629 | +0.091 / -0.551 | 0.578 / 0.644 | 0.118 / 0.131 | 14/24 · 5/24 |
| 15 | B/FF | -1.112 / -1.898 | -1.373 / -1.505 | 0.397 / 0.576 | 0.081 / 0.118 | 0/24 · 0/24 |
| 15 | A−B | +1.314 / +1.269 | +1.464 / +0.954 | 0.443 / 0.266 | 0.090 / 0.054 | 24/24 · 24/24 |

The A/B salt correlations are 0.834 / 0.900 at 40 GeV and 0.644 / 0.911 at 15 GeV.

## Covariance quadratic forms

| Dimension | Raw Q | Hartlap Q | χ² tail (Hartlap Q) | Independent-Gaussian F tail | Held out above center | Center range | Held-out maximum |
|---:|---:|---:|---:|---:|---:|---|---:|
| 57 | 146.384 | 103.719 | 1.541e-04 | 1.888e-03 | 0/200 | 102.98–110.53 | 93.14 |
| 56 | 146.045 | 104.213 | 9.789e-05 | 1.384e-03 | 0/200 | 103.48–110.68 | 91.78 |

The F law is the ideal independent Gaussian reference. The bootstrap covariance and central fit share the original data. Leave-one-out exceedances are a cross-check of the stored ensemble.

## Paired pseudo-experiments

| Tagger | Pairs | Full-truth slope difference A−B | SE | Two-sided p | HC3 SE | Bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---|
| BDT | 76 | +0.373 | 0.054 | 1.121e-09 | 0.078 | [+0.266, +0.500] |
| BDT | 51 | +0.087 | 0.041 | 0.03655 | 0.061 | [-0.002, +0.188] |
| ParT | 76 | +0.319 | 0.044 | 2.752e-10 | 0.066 | [+0.227, +0.427] |
| ParT | 51 | +0.072 | 0.034 | 0.03831 | 0.051 | [-0.003, +0.156] |

F6 contributes 46.2% for BDT and 48.8% for ParT of the centered track-loss regressor sum of squares.

| Tagger | Half-width [pp] | Pure-loss hits A / B / zero (76 pairs) |
|---|---:|---:|
| BDT | 4.210 | 72 / 73 / 67 |
| BDT | 1.687 | 62 / 55 / 40 |
| ParT | 3.870 | 73 / 74 / 64 |
| ParT | 1.674 | 63 / 57 / 38 |

| Tagger | A / B response error RMS [pp] | A−B with 95% CI [pp] | 240-toy B / zero hits | Net gain with 95% CI [pp] |
|---|---|---|---:|---|
| BDT | 1.745 / 1.692 | +0.053 [-0.302, +0.414] | 174 / 169 | +2.08 [-4.17, +8.33] |
| ParT | 1.588 / 1.594 | -0.006 [-0.299, +0.290] | 179 / 178 | +0.42 [-5.83, +6.25] |

| Tagger | Full-truth A mean residual = null mean + mean response error [pp] | Mean response error 95% CI [pp] |
|---|---|---|
| BDT | -3.907 = -4.233 + 0.326 | [-0.031, +0.671] |
| ParT | -3.355 = -3.457 + 0.102 | [-0.219, +0.417] |
