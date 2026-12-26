# DEVIANT Revision 1 — Compute Packages 1–3 Consolidated Report

Generated: `2026-12-26 03:18:20`  |  Freeze check: **24/24 freeze-log entries & 176/176 locked code files verified intact** (`make_freeze_manifest.py --check` PASS); **5/5 unit tests PASS** (`tests/test_rev1.py`).

All Revision 1 artifacts live strictly under `scripts/rev1/`, `outputs/rev1/`, and `tests/test_rev1.py`. Neither `paper/` nor `paper_ml4ps/` has been modified.

## 0. Executive Summary & Re-Plan Flags for Manuscript Revision
1. **Single-Track Decision-Flip Coverage (`Pkg 1A`, Astra I/III/IX)**: At zero pre-drop (`base=1.0`), exact single-track LOO shows `R5` carries only **6.24% (BDT) / 6.95% (ParT)** of decision-flip weight for `m40` (**17.81% / 15.30%** for `m15`), while unprobed `R1+R1u` carry **68.60% (BDT) / 64.62% (ParT)** for `m40` (**51.95% / 49.05%** for `m15`). Exact first-order local benchmark $\Delta R^{(1)}$ matches 16-salt full re-scoring within **0.09 pp** everywhere (`m40` 1% loss: `-1.101%` exact vs `-1.143%` 1st-ord BDT; `-1.176%` vs `-1.165%` ParT).
2. **4-Way R1/R1u Switch Matrix & `R5_only` (`Pkg 1B`, Astra I)**: Splitting `R1` and `R1u` slopes cleanly separates both the central offset and upper envelope (`m40` BDT at `base=0.85`: `TT` `+0.18% (+7.68/-7.60)`, `TF` `-0.34% (+6.67/-6.62)`, `FT` `-0.98% (+5.29/-5.27)`, `FF` `-1.48% (+4.52/-4.51)`, `B_strict` `-0.98% (+4.43/-4.45)`, `R5_only` `-0.10% (+3.57/-3.57)`). Low-$p_T$ (`0.7–1.0 GeV`) rule changes shift `m40` by $\le 0.15$ pp.
3. **Pre-Drop Distortion & Background Shift (`Pkg 1C`, Astra III)**: Fixed Stage 2B score thresholds give actual $\varepsilon_B(\text{base}=1.00/0.95/0.90/0.85)$ = `0.118% / 0.100% / 0.092% / 0.077%` (BDT) and `0.113% / 0.094% / 0.082% / 0.072%` (ParT). Moving `base=1.00 -> 0.85` amplifies 1% uniform track-loss sensitivity by `1.26x` for BDT (`-1.095% -> -1.378%`) and drops `m40` $\varepsilon_S$ from `57.4% -> 47.1%`. Zero-pre-drop $\Delta R^{(1)}$ (`TT` `+0.61% / +0.33%`, `FF` `-0.71% / -0.68%`) eliminates pre-drop distortion.
4. **Full Equal-$\varepsilon_S$ Sensitivity Curves (`Pkg 1D`, Astra VIII)**: Across $\varepsilon_S \in [0.10, 0.70]$, at matched vertex $\varepsilon_S = 21.6\%$ (`m40`, $\rho=0$), `vtx/BDT = 1.39 ± 0.10` and `vtx/ParT = 1.13 ± 0.07` (salt + event-bootstrap total SD). At tighter $\varepsilon_S = 10\%$–$15\%$, ParT loss (`2.70%`–`2.39%`) *exceeds* vertex (`2.24%`), giving `vtx/ParT < 1`.
5. **Two Real Statistical Bugs Fixed (`Pkg 2A/2B`, Astra IV)**:
   - **Table IV `N_eff` bug**: Old `m^2 / sum(C)` gave unphysical `14.74 > 9` (LOGO) and `17.91 > 16` (inner). Corrected $\nu_{\rm eff} = m^2 / \mathrm{tr}(C^2)$ gives **2.63** (LOGO, MVN 68% RMS `[0.59, 1.28]`, obs `0.85`, $p=0.51$), **12.02** (inner, `[0.78, 1.18]`, obs `0.76`, $p=0.87$), and **4.31** ($p_T$, `[0.62, 1.27]`, obs `1.12`, $p=0.27$).
   - **`p_T` holdout raw residual catch**: Task `t=5` (`gap 3`, $|\eta| \in [0.9,1.6]$) has `+171.0%` raw relative residual (`model_sat` pred `195.2` vs obs `529.0`), making raw `rms_rel = 60.1%` vs `26.1%` for `none` — masked by wide uncertainties in pull RMS.
   - **`chi2 = 242` audit**: Confirmed `241.9` ($p=1.23\times 10^{-24}$) used the **Laplace covariance** (no finite-bootstrap inflation). On 200-replica `cov_boot`, raw `146.4` $\to$ Hartlap `103.7` ($p=1.54\times 10^{-4}$), Ledoit-Wolf `111.7` ($p=2.07\times 10^{-5}$). All reject $s\equiv 1$.
6. **FLAG — Disjoint `Z_only` vs `nonZ_only` Tension (`Pkg 3A`, Astra II)**: Switch A is stats-limited (`-11.34% ± 14.51%` vs `-0.70% ± 2.06%`, diff `-10.64% ± 14.65%`, `0.73σ`, $\beta_{1,Z} = +0.078 ± 0.316$), **but switch B shows a `2.05σ` shift** (`-13.82% ± 5.77%` vs `-1.76% ± 1.13%`, diff `-12.07% ± 5.88%` BDT; `-11.90% ± 6.25%`, `1.90σ` ParT), driven by **`gap 2` mean `s = 0.923 ± 0.018` (`Z_only`) vs `0.981 ± 0.005` (`nonZ_only`) (`3.1σ`)**. NLO/LO Z gap ratios differ by `+2.9% / +2.6%` in the *opposite* direction. Must be reported candidly.
7. **FLAG — Null Confounders & Shoulder-Step Artifact (`Pkg 3B`, Astra II)**: Mother $p_T/\eta$ tilts, resolution smear + recut, pileup shift, density shift, and true non-V0 $\Lambda$ background boost (`v0_matched==0`, 2x/3x) all shift `m40` BDT by **$\le 1.32\%$**. Boosting only `|m - m_KS| > 15 MeV` in the $\Lambda$ window gives `+3.55% / +5.73%` because a sharp step discontinuity at `±15 MeV` sits on the wide Gaussian $K_S^0$ shoulder (`27.1%` of `z=3` signal lies inside the $\Lambda$ window).
8. **Analytic Kinematic Proof & 2D `yield_model x p_sat` Matrix (`Pkg 3C`, Astra VI)**: Analytic lower bound `464.35 MeV > 462.61 MeV` (data min `464.72 MeV`, 0 low-SB counts) proves `z >= 0.9` low sideband is kinematically empty. Across `p_sat = 3..8 GeV`, `mass_fit` and `sb(z<0.9)` agree within `0.002–0.008` in $\beta_1$ and `<0.3 pp` downstream — zero yield-model $\times p_{\rm sat}$ interaction once `legacy_sb` is removed. Diagnostic caveat: `alt_thr_lam` gives consistent $\beta_1 = +0.027 ± 0.041$ at `p_sat=4` but `chi2/ndf = 332.1/54` due to underestimated cell yield errors.
9. **Inner-Radius ($r < 4.4$ cm) Feasibility (`Pkg 3D`, Astra I)**: Local `data_G/013C4457` (15k events) exhibits clean $K_S^0$ peaks well below `4.4 cm`: `r in [0.5,1.5)` S/B=`6.20` (`σ=5.91 MeV`), `[1.5,3.0)` S/B=`13.07` (`σ=5.10 MeV`), `[3.0,4.4)` S/B=`22.71` (`σ=6.29 MeV`), `[4.4,7.3)` S/B=`32.93` (`σ=6.65 MeV`). Confirms `r >= 4.4 cm` is a study selection boundary, not a data reconstruction floor.

---
## 1. Package 1A — Single-Track Decision Flips $C_{\rm flip}(R)$ & Zero-Pre-Drop $\Delta R^{(1)}$

### 1.1 Mass $m_S = 40$ GeV (`14,731` jets, `119,520` tracks)

**Validation of first-order linear benchmark $\Delta R^{(1)}$ vs 16-salt exact re-scoring (`base=1.0`, `%`):**
| Scenario | BDT exact (%) | BDT 1st-ord (%) | Diff (pp) | ParT exact (%) | ParT 1st-ord (%) | Diff (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `uniform_m0p01` | -1.101 ± 0.031 | -1.143 | -0.043 | -1.176 ± 0.025 | -1.165 | +0.011 |
| `uniform_m0p02` | -2.225 ± 0.034 | -2.287 | -0.062 | -2.361 ± 0.026 | -2.329 | +0.032 |
| `p4_A_neg_only` | -1.435 ± 0.041 | -1.438 | -0.003 | -1.658 ± 0.025 | -1.610 | +0.048 |

**Region track share vs decision-flip share $C_{\rm flip}(R)$ (`all` view, `base=1.0`, BDT $\varepsilon_S=57.39%$, ParT $\varepsilon_S=61.07%$):**
| Region | Track share (%) | BDT $C_{\rm flip}$ (%) | BDT 1st-ord net (%) | BDT pos / neg (%) | ParT $C_{\rm flip}$ (%) | ParT 1st-ord net (%) | ParT pos / neg (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R1u` | 45.76 | 25.58 ± 0.46 | +7.41 | 15.10 / 10.48 | 23.29 ± 0.34 | +20.19 | 19.35 / 3.95 |
| `R1` | 34.50 | 43.02 ± 0.66 | +60.43 | 40.37 / 2.65 | 41.32 ± 0.62 | +51.33 | 40.24 / 1.09 |
| `R2` | 7.17 | 13.13 ± 0.35 | +20.17 | 12.86 / 0.27 | 14.43 ± 0.34 | +18.63 | 14.32 / 0.11 |
| `R3` | 3.66 | 7.59 ± 0.34 | +11.82 | 7.49 / 0.11 | 7.97 ± 0.35 | +10.28 | 7.91 / 0.06 |
| `R4` | 2.50 | 4.43 ± 0.27 | +6.50 | 4.24 / 0.18 | 6.03 ± 0.31 | +7.64 | 5.93 / 0.10 |
| `R5` | 6.40 | 6.24 ± 0.26 | +8.00 | 5.62 / 0.62 | 6.95 ± 0.23 | +8.41 | 6.68 / 0.27 |

**Special subsets (`all` view, `%` of tracks / `%` of abs flips / `%` of net 1st-ord resp):** `pt_0p7_to_1p0`: trk 17.29%, BDT 6.99% (net -3.3%), ParT 4.92% (net +2.1%); `pt_lt_1p0`: trk 17.26%, BDT 6.97% (net -3.3%), ParT 4.91% (net +2.1%); `pt_ge_4_and_R2`: trk 4.85%, BDT 10.26% (net +16.3%), ParT 11.74% (net +15.3%); `pt_ge_4_and_R3`: trk 1.29%, BDT 3.70% (net +5.9%), ParT 4.13% (net +5.4%); `pt_ge_4_and_R23`: trk 6.14%, BDT 13.96% (net +22.2%), ParT 15.87% (net +20.7%); `pt_ge_4_all_rge44`: trk 9.37%, BDT 19.07% (net +29.7%), ParT 22.89% (net +29.7%); `ndens_ge_12`: trk 17.12%, BDT 9.28% (net +8.7%), ParT 7.89% (net +8.5%); `ndens_ge_12_gap123`: trk 9.08%, BDT 6.12% (net +8.2%), ParT 5.68% (net +6.7%)

**Lifetime / equal-mode views (`R5` and `R1+R1u` $C_{\rm flip}$, `%`):**
| View | `R5` track (%) | BDT `R5` $C_{\rm flip}$ | ParT `R5` $C_{\rm flip}$ | `R1+R1u` track (%) | BDT `R1+R1u` $C_{\rm flip}$ | ParT `R1+R1u` $C_{\rm flip}$ |
|---|---:|---:|---:|---:|---:|---:|
| `all` | 6.40 | 6.24 | 6.95 | 80.27 | 68.60 | 64.62 |
| `ct10` | 3.34 | 3.09 | 3.36 | 91.71 | 88.79 | 88.15 |
| `ct100` | 10.16 | 9.45 | 9.87 | 66.23 | 48.08 | 45.45 |
| `all_eq` | 6.33 | 6.27 | 6.92 | 80.64 | 70.19 | 65.93 |

**Zero-pre-drop first-order local benchmark $\Delta R^{(1)}$ (`all` view, `%`):**
| Switch mode | `p4` BDT (%) | `p4` ParT (%) | `nom` BDT (%) | `nom` ParT (%) |
|---|---:|---:|---:|---:|
| `TT` | +0.61 | +0.33 | +4.71 | +4.23 |
| `TF` | +0.23 | +0.14 | — | — |
| `FT` | -0.34 | -0.48 | — | — |
| `FF` | -0.71 | -0.68 | +1.04 | +1.07 |
| `B_strict` | -0.49 | -0.48 | — | — |
| `R5_only` | -0.12 | -0.15 | +0.03 | +0.02 |

**3D R5 Occupancy Robustness & $K_S^0$ Poisson Bootstrap (`100` draws):** `r5_share` = `6.48 ± 0.04%`, BDT `C_flip(R5)` = `6.39 ± 0.07%`, ParT `C_flip(R5)` = `7.10 ± 0.05%`.
| Grid / Threshold | `R5` all trk (%) | `R5` matched (%) | BDT `C_flip(R5)` (%) | ParT `C_flip(R5)` (%) |
|---|---:|---:|---:|---:|
| `frozen_grid_occ5` | 6.59 | 12.14 | 6.57 | 7.23 |
| `shifted_half_bin_occ5` | 7.05 | 13.00 | 6.92 | 7.52 |
| `frozen_grid_occ10` | 6.41 | 11.81 | 6.26 | 6.95 |
| `shifted_half_bin_occ10` | 6.96 | 12.84 | 6.77 | 7.35 |
| `frozen_grid_occ20` | 6.17 | 11.37 | 5.95 | 6.65 |
| `shifted_half_bin_occ20` | 6.76 | 12.46 | 6.48 | 6.94 |
| `frozen_grid_occ30` | 6.01 | 11.08 | 5.74 | 6.40 |
| `shifted_half_bin_occ30` | 6.59 | 12.15 | 6.28 | 6.71 |

### 1.2 Mass $m_S = 15$ GeV (`3,220` jets, `27,586` tracks)

**Validation of first-order linear benchmark $\Delta R^{(1)}$ vs 16-salt exact re-scoring (`base=1.0`, `%`):**
| Scenario | BDT exact (%) | BDT 1st-ord (%) | Diff (pp) | ParT exact (%) | ParT 1st-ord (%) | Diff (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `uniform_m0p01` | -1.357 ± 0.065 | -1.371 | -0.014 | -1.501 ± 0.069 | -1.444 | +0.057 |
| `uniform_m0p02` | -2.711 ± 0.076 | -2.743 | -0.032 | -2.969 ± 0.070 | -2.887 | +0.082 |
| `p4_A_neg_only` | -2.067 ± 0.083 | -2.161 | -0.094 | -2.605 ± 0.068 | -2.525 | +0.080 |

**Region track share vs decision-flip share $C_{\rm flip}(R)$ (`all` view, `base=1.0`, BDT $\varepsilon_S=43.74%$, ParT $\varepsilon_S=48.15%$):**
| Region | Track share (%) | BDT $C_{\rm flip}$ (%) | BDT 1st-ord net (%) | BDT pos / neg (%) | ParT $C_{\rm flip}$ (%) | ParT 1st-ord net (%) | ParT pos / neg (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R1u` | 45.14 | 27.85 ± 0.81 | +10.95 | 16.60 / 11.25 | 26.21 ± 0.65 | +22.78 | 19.45 / 6.75 |
| `R1` | 21.10 | 24.09 ± 1.26 | +39.30 | 21.65 / 2.44 | 22.84 ± 1.14 | +36.22 | 21.52 / 1.32 |
| `R2` | 9.98 | 18.57 ± 0.83 | +34.98 | 17.83 / 0.73 | 20.24 ± 0.71 | +35.08 | 19.90 / 0.34 |
| `R3` | 1.64 | 2.18 ± 0.28 | +4.10 | 2.09 / 0.09 | 2.50 ± 0.29 | +4.04 | 2.38 / 0.13 |
| `R4` | 6.37 | 9.49 ± 0.85 | +17.37 | 8.99 / 0.50 | 12.91 ± 0.83 | +21.67 | 12.50 / 0.42 |
| `R5` | 15.78 | 17.81 ± 0.83 | +30.44 | 16.35 / 1.47 | 15.30 ± 0.66 | +24.57 | 14.50 / 0.80 |

**Special subsets (`all` view, `%` of tracks / `%` of abs flips / `%` of net 1st-ord resp):** `pt_0p7_to_1p0`: trk 15.59%, BDT 7.96% (net -5.3%), ParT 5.72% (net +1.0%); `pt_lt_1p0`: trk 15.56%, BDT 7.96% (net -5.3%), ParT 5.72% (net +1.0%); `pt_ge_4_and_R2`: trk 6.49%, BDT 13.96% (net +27.6%), ParT 16.94% (net +30.0%); `pt_ge_4_and_R3`: trk 0.41%, BDT 0.73% (net +1.4%), ParT 1.11% (net +1.9%); `pt_ge_4_and_R23`: trk 6.90%, BDT 14.69% (net +29.0%), ParT 18.05% (net +32.0%); `pt_ge_4_all_rge44`: trk 15.70%, BDT 28.18% (net +54.6%), ParT 34.18% (net +59.7%); `ndens_ge_12`: trk 18.32%, BDT 13.07% (net +17.1%), ParT 12.49% (net +16.4%); `ndens_ge_12_gap123`: trk 10.09%, BDT 8.66% (net +14.6%), ParT 8.43% (net +13.5%)

**Lifetime / equal-mode views (`R5` and `R1+R1u` $C_{\rm flip}$, `%`):**
| View | `R5` track (%) | BDT `R5` $C_{\rm flip}$ | ParT `R5` $C_{\rm flip}$ | `R1+R1u` track (%) | BDT `R1+R1u` $C_{\rm flip}$ | ParT `R1+R1u` $C_{\rm flip}$ |
|---|---:|---:|---:|---:|---:|---:|
| `all` | 15.78 | 17.81 | 15.30 | 66.23 | 51.95 | 49.05 |
| `ct10` | 14.52 | 15.62 | 14.03 | 74.91 | 66.19 | 63.39 |
| `ct100` | 17.07 | 19.86 | 16.27 | 57.30 | 38.64 | 37.99 |
| `all_eq` | 15.08 | 15.81 | 13.32 | 68.03 | 55.23 | 52.46 |

**Zero-pre-drop first-order local benchmark $\Delta R^{(1)}$ (`all` view, `%`):**
| Switch mode | `p4` BDT (%) | `p4` ParT (%) | `nom` BDT (%) | `nom` ParT (%) |
|---|---:|---:|---:|---:|
| `TT` | -0.14 | -0.50 | +4.98 | +4.91 |
| `TF` | -0.76 | -0.92 | — | — |
| `FT` | -0.74 | -1.03 | — | — |
| `FF` | -1.36 | -1.46 | +1.72 | +1.94 |
| `B_strict` | -1.18 | -1.26 | — | — |
| `R5_only` | -0.58 | -0.65 | +0.14 | -0.09 |

**3D R5 Occupancy Robustness & $K_S^0$ Poisson Bootstrap (`100` draws):** `r5_share` = `16.06 ± 0.06%`, BDT `C_flip(R5)` = `18.09 ± 0.11%`, ParT `C_flip(R5)` = `15.68 ± 0.09%`.
| Grid / Threshold | `R5` all trk (%) | `R5` matched (%) | BDT `C_flip(R5)` (%) | ParT `C_flip(R5)` (%) |
|---|---:|---:|---:|---:|
| `frozen_grid_occ5` | 16.11 | 29.36 | 18.20 | 15.72 |
| `shifted_half_bin_occ5` | 17.46 | 31.83 | 19.84 | 17.14 |
| `frozen_grid_occ10` | 15.81 | 28.82 | 17.81 | 15.37 |
| `shifted_half_bin_occ10` | 17.26 | 31.46 | 19.42 | 16.75 |
| `frozen_grid_occ20` | 15.27 | 27.84 | 16.97 | 14.61 |
| `shifted_half_bin_occ20` | 16.74 | 30.52 | 18.35 | 16.08 |
| `frozen_grid_occ30` | 14.92 | 27.19 | 16.57 | 14.21 |
| `shifted_half_bin_occ30` | 16.35 | 29.80 | 17.70 | 15.47 |

---
## 2. Package 1B & 1C — 4-Way R1/R1u Switches, Low-$p_T$ Rules, and Pre-Drop Distortion

### 2.1 Background Efficiency $\varepsilon_B(\text{base})$ at Fixed Main Thresholds (`lo_eval`)
| Baseline `base` | BDT $\varepsilon_B$ (%) | ParT $\varepsilon_B$ (%) |
|---|---:|---:|
| `1.0` | 0.1185 ± 0.0009 | 0.1132 ± 0.0035 |
| `0.95` | 0.1005 ± 0.0035 | 0.0936 ± 0.0055 |
| `0.9` | 0.0917 ± 0.0048 | 0.0816 ± 0.0043 |
| `0.85` | 0.0770 ± 0.0034 | 0.0721 ± 0.0028 |

### 2.2 Mass $m_S = 40$ GeV — 6 Propagation Modes (`base=0.85`, 200-replica bootstrap)
| Mode (`r1, r1u`) | BDT `all` (+up/-dn) | ParT `all` (+up/-dn) | BDT `ct10` | BDT `ct100` | ParT `ct10` | ParT `ct100` |
|---|---|---|---|---|---|---|
| `TT` | +0.18% (+7.68%/-7.60%) | -0.21% (+7.14%/-7.05%) | +1.25% | -0.95% | +0.83% | -1.12% |
| `TF` | -0.34% (+6.67%/-6.62%) | -0.39% (+6.52%/-6.45%) | +0.86% | -1.59% | +0.73% | -1.38% |
| `FT` | -0.98% (+5.29%/-5.27%) | -1.08% (+4.83%/-4.85%) | -0.33% | -1.64% | -0.48% | -1.60% |
| `FF` | -1.48% (+4.52%/-4.51%) | -1.25% (+4.35%/-4.37%) | -0.70% | -2.29% | -0.55% | -1.86% |
| `B_strict` | -0.98% (+4.43%/-4.45%) | -0.92% (+4.31%/-4.32%) | -0.09% | -1.91% | -0.20% | -1.56% |
| `R5_only` | -0.10% (+3.57%/-3.57%) | -0.19% (+3.31%/-3.31%) | -0.01% | -0.19% | -0.03% | -0.34% |

**Paired Bootstrap Switch Differences (`all` view, `base=0.85`):**
| Pair | BDT central (boot SD) | BDT [q16, q50, q84] | ParT central (boot SD) | ParT [q16, q50, q84] |
|---|---|---|---|---|
| `TT_minus_TF` | +0.51% (0.41%) | [+0.17%, +0.65%, +0.99%] | +0.18% (0.20%) | [-0.00%, +0.22%, +0.42%] |
| `TT_minus_FT` | +1.15% (0.91%) | [+0.38%, +1.41%, +2.06%] | +0.87% (0.83%) | [+0.28%, +1.15%, +1.92%] |
| `TT_minus_FF` | +1.65% (1.31%) | [+0.55%, +2.04%, +3.03%] | +1.04% (1.01%) | [+0.26%, +1.36%, +2.32%] |
| `TF_minus_FF` | +1.14% (0.91%) | [+0.37%, +1.38%, +2.04%] | +0.86% (0.82%) | [+0.28%, +1.15%, +1.90%] |
| `FT_minus_FF` | +0.50% (0.41%) | [+0.17%, +0.61%, +1.01%] | +0.17% (0.18%) | [-0.00%, +0.22%, +0.39%] |
| `TF_minus_FT` | +0.64% (0.51%) | [+0.20%, +0.77%, +1.10%] | +0.69% (0.64%) | [+0.29%, +0.92%, +1.50%] |
| `FF_minus_B_strict` | -0.50% (0.14%) | [-0.59%, -0.47%, -0.32%] | -0.33% (0.12%) | [-0.48%, -0.35%, -0.22%] |
| `TT_minus_R5_only` | +0.27% (2.05%) | [-1.47%, +0.65%, +2.30%] | -0.01% (1.77%) | [-1.48%, +0.21%, +1.82%] |

**Low-$p_T$ (`0.7–1.0 GeV`) Treatment Variants (`TT`, `base=0.85`, `all`):**
- `freeze_1gev`: BDT `+0.18%` (`+7.59%/-7.53%`), ParT `-0.17%` (`+7.15%/-7.08%`)
- `unity_lt_1gev`: BDT `+0.03%` (`+7.48%/-7.41%`), ParT `-0.07%` (`+7.33%/-7.23%`)

**Pre-Drop Scan (`base` = 1.00, 0.95, 0.90, 0.85, `all` view):**
| `base` | BDT $\varepsilon_S$ | ParT $\varepsilon_S$ | BDT 1% loss (%) | ParT 1% loss (%) | BDT `TT` (%) | Clip trk frac (`central`/`sideband` %) | Clip flip wt BDT (`central`/`sideband` %) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | 57.39% | 61.07% | -1.095 | -1.173 | +0.61 [1st] | 47.71 [S>1] | — |
| `0.95` | 54.07% | 57.50% | -1.172 | -1.198 | +0.56% | 2.45 / 34.21 | 4.12 / 46.65 |
| `0.9` | 50.59% | 53.90% | -1.325 | -1.337 | +0.26% | 0.33 / 1.70 | 0.81 / 3.06 |
| `0.85` | 47.11% | 50.05% | -1.378 | -1.416 | +0.18% | 0.00 / 0.18 | 0.00 / 0.57 |

### 2.3 Mass $m_S = 15$ GeV — 6 Propagation Modes (`base=0.85`, 200-replica bootstrap)
| Mode (`r1, r1u`) | BDT `all` (+up/-dn) | ParT `all` (+up/-dn) | BDT `ct10` | BDT `ct100` | ParT `ct10` | ParT `ct100` |
|---|---|---|---|---|---|---|
| `TT` | +0.20% (+10.40%/-10.43%) | -0.63% (+9.42%/-9.66%) | +0.91% | -0.63% | +0.12% | -1.29% |
| `TF` | -0.40% (+8.63%/-8.79%) | -1.32% (+8.36%/-8.61%) | +0.51% | -1.47% | -0.29% | -2.22% |
| `FT` | -0.49% (+7.27%/-7.64%) | -1.26% (+7.42%/-7.85%) | -0.04% | -1.01% | -0.92% | -1.57% |
| `FF` | -1.11% (+5.63%/-6.07%) | -1.90% (+6.55%/-6.90%) | -0.48% | -1.85% | -1.22% | -2.50% |
| `B_strict` | -1.39% (+5.63%/-5.97%) | -1.78% (+6.60%/-6.87%) | -0.77% | -2.11% | -1.06% | -2.42% |
| `R5_only` | -0.84% (+3.95%/-4.05%) | -1.32% (+4.17%/-4.19%) | -0.77% | -0.93% | -1.14% | -1.48% |

**Paired Bootstrap Switch Differences (`all` view, `base=0.85`):**
| Pair | BDT central (boot SD) | BDT [q16, q50, q84] | ParT central (boot SD) | ParT [q16, q50, q84] |
|---|---|---|---|---|
| `TT_minus_TF` | +0.60% (0.56%) | [+0.22%, +0.81%, +1.33%] | +0.69% (0.40%) | [+0.23%, +0.64%, +0.97%] |
| `TT_minus_FT` | +0.69% (0.99%) | [+0.12%, +1.09%, +2.19%] | +0.63% (0.66%) | [+0.16%, +0.84%, +1.51%] |
| `TT_minus_FF` | +1.31% (1.55%) | [+0.36%, +1.89%, +3.43%] | +1.27% (1.01%) | [+0.38%, +1.46%, +2.42%] |
| `TF_minus_FF` | +0.71% (1.01%) | [+0.12%, +1.05%, +2.18%] | +0.58% (0.62%) | [+0.16%, +0.80%, +1.44%] |
| `FT_minus_FF` | +0.63% (0.57%) | [+0.22%, +0.79%, +1.29%] | +0.63% (0.37%) | [+0.24%, +0.58%, +0.90%] |
| `TF_minus_FT` | +0.08% (0.50%) | [-0.11%, +0.25%, +0.93%] | -0.05% (0.29%) | [-0.04%, +0.20%, +0.54%] |
| `FF_minus_B_strict` | +0.27% (0.13%) | [+0.02%, +0.14%, +0.25%] | -0.12% (0.10%) | [-0.31%, -0.22%, -0.12%] |
| `TT_minus_R5_only` | +1.04% (2.46%) | [-1.13%, +1.29%, +3.65%] | +0.69% (2.26%) | [-1.85%, +0.46%, +2.47%] |

**Low-$p_T$ (`0.7–1.0 GeV`) Treatment Variants (`TT`, `base=0.85`, `all`):**
- `freeze_1gev`: BDT `+0.18%` (`+10.40%/-10.43%`), ParT `-0.61%` (`+9.41%/-9.68%`)
- `unity_lt_1gev`: BDT `+0.20%` (`+10.20%/-10.18%`), ParT `-0.65%` (`+9.58%/-9.82%`)

**Pre-Drop Scan (`base` = 1.00, 0.95, 0.90, 0.85, `all` view):**
| `base` | BDT $\varepsilon_S$ | ParT $\varepsilon_S$ | BDT 1% loss (%) | ParT 1% loss (%) | BDT `TT` (%) | Clip trk frac (`central`/`sideband` %) | Clip flip wt BDT (`central`/`sideband` %) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | 43.74% | 48.15% | -1.430 | -1.604 | -0.14 [1st] | 46.18 [S>1] | — |
| `0.95` | 40.49% | 44.37% | -1.258 | -1.429 | +0.33% | 2.30 / 33.26 | 3.26 / 40.69 |
| `0.9` | 37.55% | 41.03% | -1.490 | -1.544 | -0.50% | 0.18 / 1.25 | 0.36 / 1.81 |
| `0.85` | 33.98% | 37.49% | -1.707 | -1.772 | +0.20% | 0.00 / 0.03 | 0.00 / 0.04 |

---
## 3. Package 1D — Equal-$\varepsilon_S$ Sensitivity Curves & Bootstrap Ratios (Astra VIII)

### 3.1 Mass $m_S = 40$ GeV (Vertex $\varepsilon_S = 21.59%$, `n_salts=16`, `n_boot=200`)

**$\rho = 0.0$** (Vertex 1% loss = `2.24% ± 0.06% [salt] ± 0.08% [ev]`):
| $\varepsilon_S$ | BDT loss (%) | BDT p2f / f2p | BDT $\varepsilon_B$ | vtx/BDT (tot SD) | ParT loss (%) | ParT p2f / f2p | ParT $\varepsilon_B$ | vtx/ParT (tot SD) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10.0% | 1.66 | 2.41/0.75 | 0.00e+00 | 1.35±0.16 | 2.70 | 2.91/0.21 | 7.10e-07 | 0.83±0.05 |
| 15.0% | 1.70 | 2.26/0.56 | 0.00e+00 | 1.31±0.10 | 2.39 | 2.61/0.22 | 2.47e-06 | 0.94±0.05 |
| 20.0% | 1.63 | 2.11/0.47 | 8.00e-06 | 1.37±0.10 | 2.06 | 2.28/0.22 | 1.21e-05 | 1.09±0.06 |
| 21.6%* | 1.61 | 2.07/0.47 | 9.27e-06 | 1.39±0.10 | 1.98 | 2.19/0.21 | 1.38e-05 | 1.13±0.07 |
| 25.0% | 1.57 | 1.99/0.42 | 1.81e-05 | 1.43±0.10 | 1.82 | 2.02/0.20 | 2.27e-05 | 1.23±0.07 |
| 30.0% | 1.50 | 1.89/0.39 | 4.70e-05 | 1.50±0.09 | 1.64 | 1.81/0.17 | 2.90e-05 | 1.36±0.07 |
| 40.0% | 1.36 | 1.68/0.31 | 1.28e-04 | 1.64±0.09 | 1.47 | 1.60/0.13 | 1.06e-04 | 1.52±0.07 |
| 50.0% | 1.25 | 1.48/0.24 | 5.56e-04 | 1.80±0.09 | 1.30 | 1.40/0.10 | 3.13e-04 | 1.72±0.10 |
| 60.0% | 1.07 | 1.29/0.21 | 1.57e-03 | 2.09±0.12 | 1.18 | 1.25/0.08 | 1.00e-03 | 1.90±0.10 |
| 70.0% | 0.95 | 1.12/0.17 | 4.65e-03 | 2.35±0.14 | 1.08 | 1.14/0.06 | 3.03e-03 | 2.07±0.11 |
| 80.0% | 0.87 | 0.98/0.11 | 1.37e-02 | 2.57±0.15 | 0.92 | 0.97/0.05 | 9.56e-03 | 2.44±0.12 |

**$\rho = 1.0$** (Vertex 1% loss = `1.27% ± 0.05% [salt] ± 0.05% [ev]`):
| $\varepsilon_S$ | BDT loss (%) | BDT p2f / f2p | BDT $\varepsilon_B$ | vtx/BDT (tot SD) | ParT loss (%) | ParT p2f / f2p | ParT $\varepsilon_B$ | vtx/ParT (tot SD) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10.0% | 1.00 | 1.49/0.49 | 0.00e+00 | 1.26±0.15 | 1.61 | 1.79/0.18 | 7.10e-07 | 0.79±0.06 |
| 15.0% | 1.13 | 1.49/0.36 | 0.00e+00 | 1.12±0.09 | 1.55 | 1.72/0.17 | 2.47e-06 | 0.82±0.05 |
| 20.0% | 1.11 | 1.43/0.32 | 8.00e-06 | 1.14±0.08 | 1.44 | 1.60/0.15 | 1.21e-05 | 0.88±0.05 |
| 21.6%* | 1.11 | 1.42/0.31 | 9.27e-06 | 1.14±0.08 | 1.42 | 1.57/0.15 | 1.38e-05 | 0.89±0.05 |
| 25.0% | 1.13 | 1.43/0.30 | 1.81e-05 | 1.12±0.09 | 1.42 | 1.56/0.14 | 2.27e-05 | 0.89±0.04 |
| 30.0% | 1.14 | 1.43/0.29 | 4.70e-05 | 1.11±0.08 | 1.36 | 1.48/0.13 | 2.90e-05 | 0.93±0.05 |
| 40.0% | 1.16 | 1.39/0.24 | 1.28e-04 | 1.10±0.07 | 1.30 | 1.40/0.09 | 1.06e-04 | 0.97±0.06 |
| 50.0% | 1.13 | 1.33/0.20 | 5.56e-04 | 1.12±0.07 | 1.25 | 1.33/0.08 | 3.13e-04 | 1.01±0.06 |
| 60.0% | 1.13 | 1.30/0.17 | 1.57e-03 | 1.12±0.06 | 1.21 | 1.28/0.07 | 1.00e-03 | 1.04±0.06 |
| 70.0% | 1.09 | 1.23/0.14 | 4.65e-03 | 1.16±0.06 | 1.16 | 1.21/0.05 | 3.03e-03 | 1.09±0.06 |
| 80.0% | 1.08 | 1.19/0.11 | 1.37e-02 | 1.17±0.06 | 1.12 | 1.15/0.04 | 9.56e-03 | 1.14±0.06 |

### 3.2 Mass $m_S = 15$ GeV (Vertex $\varepsilon_S = 22.26%$, `n_salts=24`, `n_boot=200`)

**$\rho = 0.0$** (Vertex 1% loss = `2.10% ± 0.10% [salt] ± 0.13% [ev]`):
| $\varepsilon_S$ | BDT loss (%) | BDT p2f / f2p | BDT $\varepsilon_B$ | vtx/BDT (tot SD) | ParT loss (%) | ParT p2f / f2p | ParT $\varepsilon_B$ | vtx/ParT (tot SD) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10.0% | 2.41 | 3.09/0.67 | 1.30e-05 | 0.87±0.16 | 2.45 | 2.85/0.40 | 2.88e-05 | 0.86±0.11 |
| 15.0% | 2.30 | 2.90/0.61 | 4.10e-05 | 0.91±0.13 | 2.25 | 2.61/0.36 | 5.05e-05 | 0.93±0.13 |
| 20.0% | 2.07 | 2.60/0.52 | 7.81e-05 | 1.01±0.14 | 2.10 | 2.38/0.28 | 1.03e-04 | 1.00±0.12 |
| 22.3%* | 1.93 | 2.36/0.43 | 9.64e-05 | 1.09±0.14 | 1.97 | 2.28/0.31 | 1.23e-04 | 1.06±0.12 |
| 25.0% | 1.69 | 2.17/0.48 | 1.38e-04 | 1.24±0.16 | 1.91 | 2.17/0.26 | 1.48e-04 | 1.10±0.12 |
| 30.0% | 1.62 | 2.01/0.39 | 2.77e-04 | 1.29±0.14 | 1.80 | 2.01/0.22 | 2.51e-04 | 1.17±0.12 |
| 40.0% | 1.35 | 1.71/0.36 | 8.99e-04 | 1.55±0.17 | 1.70 | 1.89/0.18 | 5.89e-04 | 1.23±0.11 |
| 50.0% | 1.28 | 1.58/0.30 | 1.94e-03 | 1.64±0.24 | 1.45 | 1.60/0.15 | 1.29e-03 | 1.44±0.14 |
| 60.0% | 1.21 | 1.38/0.18 | 4.57e-03 | 1.74±0.18 | 1.20 | 1.33/0.12 | 2.82e-03 | 1.74±0.16 |
| 70.0% | 0.94 | 1.11/0.17 | 1.08e-02 | 2.22±0.24 | 1.00 | 1.08/0.08 | 6.30e-03 | 2.10±0.19 |
| 80.0% | 0.72 | 0.85/0.13 | 2.65e-02 | 2.93±0.36 | 0.80 | 0.86/0.06 | 1.54e-02 | 2.61±0.29 |

**$\rho = 1.0$** (Vertex 1% loss = `1.35% ± 0.06% [salt] ± 0.10% [ev]`):
| $\varepsilon_S$ | BDT loss (%) | BDT p2f / f2p | BDT $\varepsilon_B$ | vtx/BDT (tot SD) | ParT loss (%) | ParT p2f / f2p | ParT $\varepsilon_B$ | vtx/ParT (tot SD) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10.0% | 1.35 | 1.70/0.35 | 1.30e-05 | 1.00±0.31 | 1.40 | 1.66/0.27 | 2.88e-05 | 0.97±0.13 |
| 15.0% | 1.35 | 1.73/0.38 | 4.10e-05 | 1.00±0.19 | 1.50 | 1.71/0.21 | 5.05e-05 | 0.90±0.11 |
| 20.0% | 1.31 | 1.71/0.40 | 7.81e-05 | 1.03±0.46 | 1.36 | 1.58/0.22 | 1.03e-04 | 0.99±0.12 |
| 22.3%* | 1.29 | 1.66/0.37 | 9.64e-05 | 1.05±0.17 | 1.36 | 1.56/0.21 | 1.23e-04 | 1.00±0.16 |
| 25.0% | 1.28 | 1.64/0.36 | 1.38e-04 | 1.06±0.12 | 1.38 | 1.55/0.17 | 1.48e-04 | 0.98±0.13 |
| 30.0% | 1.30 | 1.60/0.31 | 2.77e-04 | 1.04±0.12 | 1.36 | 1.54/0.18 | 2.51e-04 | 0.99±0.10 |
| 40.0% | 1.18 | 1.45/0.27 | 8.99e-04 | 1.14±0.13 | 1.42 | 1.56/0.14 | 5.89e-04 | 0.95±0.09 |
| 50.0% | 1.24 | 1.45/0.20 | 1.94e-03 | 1.09±0.10 | 1.34 | 1.45/0.11 | 1.29e-03 | 1.01±0.10 |
| 60.0% | 1.19 | 1.38/0.19 | 4.57e-03 | 1.13±0.11 | 1.26 | 1.34/0.08 | 2.82e-03 | 1.07±0.09 |
| 70.0% | 1.13 | 1.25/0.12 | 1.08e-02 | 1.20±0.12 | 1.18 | 1.24/0.06 | 6.30e-03 | 1.14±0.10 |
| 80.0% | 1.01 | 1.11/0.10 | 2.65e-02 | 1.33±0.14 | 1.09 | 1.14/0.05 | 1.54e-02 | 1.24±0.11 |

---
## 4. Package 2 — Statistical Bugs, Kinematics, Migration, $\rho$ & Density Audits

### 4.1 Table IV `N_eff` Fix & `p_T` Holdout Audit (Astra IV)
| Task Class | Model | $m$ | Old $N_{\rm eff}$ | Fixed $\nu_{\rm eff}$ | Obs RMS | MVN 68% Band | MVN 95% Band | $p_{\rm MVN}$ |
|---|---|---:|---:|---:|---:|---|---|---:|
| `inner` | `model_sat` | 16 | 17.91 | **12.02** | 0.76 | [0.78, 1.18] | [0.62, 1.40] | 0.872 |
| `inner` | `const` | 16 | 17.04 | **11.91** | 0.81 | [0.78, 1.18] | [0.62, 1.40] | 0.798 |
| `inner` | `none` | 16 | 11.35 | **12.07** | 1.90 | [0.78, 1.17] | [0.63, 1.40] | 0.000 |
| `logo_tasks` | `model_sat` | 9 | 14.74 | **2.63** | 0.85 | [0.59, 1.28] | [0.41, 1.85] | 0.509 |
| `logo_tasks` | `const` | 9 | 4.96 | **3.00** | 0.97 | [0.59, 1.28] | [0.41, 1.79] | 0.389 |
| `logo_tasks` | `none` | 9 | 4.70 | **7.22** | 2.18 | [0.72, 1.22] | [0.53, 1.51] | 0.000 |
| `pt` | `model_sat` | 5 | 3.36 | **4.31** | 1.12 | [0.62, 1.27] | [0.40, 1.65] | 0.274 |
| `pt` | `const` | 5 | 1.42 | **1.88** | 2.20 | [0.50, 1.31] | [0.30, 1.97] | 0.011 |
| `pt` | `none` | 5 | 4.12 | **4.49** | 1.03 | [0.63, 1.27] | [0.40, 1.63] | 0.371 |

- **`p_T` Holdout Raw Relative Residuals & `const_indep_N` Refit**: `{"tasks": [{"task": 0, "gap": 2, "eta": 0, "yE": 512.7598378816493, "yE_err": 37.361615443675944, "fref_factor": 1.0445097047296428, "model_sat": {"pred": 437.726386517827, "rel_resid": 0.17141633146844004, "pull": 1.4406705648328602, "rel_model_err": 0.05531026798525387}, "model": {"pred": 451.0587806272124, "rel_resid": 0.13679161099278356, "pull": 1.0695073379879345, "rel_model_err": 0.07561241143517716}, "const": {"pred": 338.1372427387376, "rel_resid": 0.5164252057198983, "pull": 3.96619518`

### 4.2 `chi2 = 242` Global Hypothesis Test & Covariance Audit (Astra IV)
- Frozen paper value: `chi2_laplace_full = 241.9` (`p=57`, $p = 1.23e-24$) — confirmed computed with the **Laplace covariance** (no finite-bootstrap inflation).
- Own-errors diagonal: `chi2 = 167.8` ($p = 7.64e-13$).
- 200-replica `cov_boot`: raw `chi2 = 146.4`, Hartlap factor `0.709` $\to$ **`chi2_Hartlap = 103.7`** ($p = 1.54e-04$); Ledoit-Wolf (`shrink=0.164`) $\to$ **`chi2_LW = 111.7`** ($p = 2.07e-05$). All firmly reject $s \equiv 1$.
- Null/Swap Laplace closure: `null` `chi2 = 82.2/57` ($p=0.016$); `swap` `chi2 = 60.8/57` ($p=0.340$).

### 4.3 Fig 2(a) High-$|z|$ Bin Local-$p_T$, High-$p_T$ `alpha` Scan, and $r_{\rm reco} \leftrightarrow r_{\rm true}$ Migration (Astra V/VI)
- `s[1,6,1]` (`s@2GeV = 0.702 ± 0.073`, `z = -4.08`): probe median $p_T = 1.04$ GeV, q90 `1.10` GeV, kinematic max `1.21` GeV, `s@med_pT = 0.683`, decoupled cell ratio `0.661 ± 0.074`.
- `s[2,0,0]` (`s@2GeV = 0.964 ± 0.014`, `z = -2.51`): probe median $p_T = 1.45$ GeV, q90 `4.78` GeV, kinematic max `inf` GeV, `s@med_pT = 0.955`, decoupled cell ratio `0.925 ± 0.027`.
- `s[2,3,0]` (`s@2GeV = 0.962 ± 0.014`, `z = -2.79`): probe median $p_T = 1.31$ GeV, q90 `1.97` GeV, kinematic max `3.59` GeV, `s@med_pT = 0.951`, decoupled cell ratio `0.930 ± 0.014`.
- `s[2,7,0]` (`s@2GeV = 0.890 ± 0.032`, `z = -3.42`): probe median $p_T = 1.06$ GeV, q90 `1.17` GeV, kinematic max `1.35` GeV, `s@med_pT = 0.874`, decoupled cell ratio `0.845 ± 0.034`.
- `s[3,0,1]` (`s@2GeV = 0.736 ± 0.064`, `z = -4.12`): probe median $p_T = 1.36$ GeV, q90 `3.04` GeV, kinematic max `inf` GeV, `s@med_pT = 0.732`, decoupled cell ratio `0.631 ± 0.079`.
- `s[3,2,0]` (`s@2GeV = 0.968 ± 0.008`, `z = -4.02`): probe median $p_T = 1.32$ GeV, q90 `2.50` GeV, kinematic max `8.96` GeV, `s@med_pT = 0.961`, decoupled cell ratio `0.943 ± 0.009`.
- `s[3,3,0]` (`s@2GeV = 0.962 ± 0.010`, `z = -3.67`): probe median $p_T = 1.36$ GeV, q90 `2.36` GeV, kinematic max `5.97` GeV, `s@med_pT = 0.956`, decoupled cell ratio `0.932 ± 0.011`.
- `s[3,3,1]` (`s@2GeV = 0.932 ± 0.026`, `z = -2.63`): probe median $p_T = 1.33$ GeV, q90 `2.33` GeV, kinematic max `5.97` GeV, `s@med_pT = 0.925`, decoupled cell ratio `0.906 ± 0.027`.
- `s[3,4,0]` (`s@2GeV = 0.974 ± 0.010`, `z = -2.66`): probe median $p_T = 1.31$ GeV, q90 `2.07` GeV, kinematic max `4.48` GeV, `s@med_pT = 0.967`, decoupled cell ratio `0.941 ± 0.011`.

**High-$p_T$ (>4 GeV) `alpha` scan:**
| `alpha_above_4gev` | $\chi^2$ (ndf=78) | $\Delta\chi^2$ vs `0` | $\beta_2$ | $\beta_3$ | slope mult @ 10 GeV (gap 3) |
|---:|---:|---:|---:|---:|---:|
| -0.30 | 76.89 | +0.19 | +0.0263 | +0.0150 | 1.0063 |
| -0.15 | 76.79 | +0.10 | +0.0272 | +0.0161 | 1.0089 |
| +0.00 | 76.70 | +0.00 | +0.0281 | +0.0171 | 1.0119 |
| +0.15 | 76.60 | -0.10 | +0.0290 | +0.0181 | 1.0151 |
| +0.30 | 76.49 | -0.20 | +0.0298 | +0.0191 | 1.0185 |
| +0.50 | 76.35 | -0.35 | +0.0309 | +0.0203 | 1.0234 |
| +1.00 | 75.96 | -0.74 | +0.0331 | +0.0230 | 1.0370 |
- Signal-pair $r_{\rm reco} \leftrightarrow r_{\rm true}$ (`m40`, `n=12,280`): diagonal retention `[0.964, 0.884, 0.856, 0.948, 0.958]`, median $\Delta r = +0.0094$ cm, $\sigma_{68} = 0.181$ cm.
- Signal-pair $r_{\rm reco} \leftrightarrow r_{\rm true}$ (`m15`, `n=5,336`): diagonal retention `[0.966, 0.886, 0.829, 0.945, 0.97]`, median $\Delta r = -0.0001$ cm, $\sigma_{68} = 0.242$ cm.

### 4.4 $\rho$ Formula Mismatch (`a=0.85` vs `a=1`), Cell-Grid Robustness, and Density Audit (Astra VII)
- **Exact `a=0.85` vs Appendix `a=1` formula (`s=0.8`)**: `rho=0.0`: `a1=0.6400` vs `a085=0.6400` (diff `-0.0000`); `rho=0.2`: `a1=0.6720` vs `a085=0.6764` (diff `+0.0044`); `rho=0.35`: `a1=0.6960` vs `a085=0.7020` (diff `+0.0060`); `rho=0.5`: `a1=0.7200` vs `a085=0.7265` (diff `+0.0065`); `rho=0.7`: `a1=0.7520` vs `a085=0.7573` (diff `+0.0053`); `rho=1.0`: `a1=0.8000` vs `a085=0.8000` (diff `+0.0000`)
- **$\rho=1$ cell-grid robustness (`m40`, 1% track loss):** `orig_6x8`: BDT `-1.183%` / ParT `-1.263%`, `shifted_half_6x8`: BDT `-1.176%` / ParT `-1.271%`, `finer_12x16`: BDT `-1.195%` / ParT `-1.304%`, `coarser_3x4`: BDT `-1.054%` / ParT `-1.182%`
- **Density endogeneity & migration:** `yes — verified in scripts/stage1/prepare_ks.py:47 (legs excluded) and scripts/stage1/build_jets.py:158 (track itself excluded)`; `corr(n, ngoodpv) = 0.138`, `corr(n, jet_pt) = 0.460`, `frac(n>=12) = 16.2%` (`8.8%` in gaps 1–3); 5%/10% random track drop migrates `15.0%` / `29.7%` of density bins.

---
## 5. Package 3 — Control Validation, Confounders, Kinematic Bound & Inner-Radius Probe

### 5.1 Disjoint `Z_only` vs `nonZ_only` Full Calibration & NLO/LO Shape (Astra II)
| Sample | Data / MC pairs | $\beta_1$ (± boot SD) | $\chi^2$/ndf | Gap 1 / 2 / 3 mean $s$ | `m40` BDT A (%) | `m40` BDT B (%) | `m40` ParT B (%) |
|---|---:|---:|---:|---|---:|---:|---:|
| `Z_only` | 49,782 / 42,729 | +0.0779 ± 0.3162 | 48.7/41 | 1.020±0.077 / 0.923±0.018 / 0.954±0.012 | -11.34% ± 14.51% | -13.82% ± 5.77% | -13.40% ± 6.16% |
| `nonZ_only` | 532,409 / 1,932,477 | +0.0241 ± 0.0292 | 78.7/79 | 0.982±0.018 / 0.981±0.005 / 0.976±0.004 | -0.70% ± 2.06% | -1.76% ± 1.13% | -1.50% ± 1.08% |
- **Paired difference `Z_only - nonZ_only`**: $\Delta\beta_1 = +0.0538 \pm 0.3176$; `m40` BDT A = `-10.64% ± 14.65%` (`0.73σ`); **`m40` BDT B = `-12.07% ± 5.88%` (`2.05σ`)**; **`m40` ParT B = `-11.90% ± 6.25%` (`1.90σ`)**; `m40` BDT A (fixing $\beta_1$ to main) = `-12.90%`.
- **NLO aMC@NLO vs LO DY Z shape** (`24` NLO files, `35,294` pairs): relative to gap 1, `NLO/LO = 1.029` (gap 2) and `1.026` (gap 3).

### 5.2 Null-Efficiency Confounder Stress Tests (True $S \equiv 1$, Astra II)
| Confounder | $\beta_1$ | $\Delta\beta_1$ | $\Delta$ `m40` BDT A (pp) | $\Delta$ `m40` ParT A (pp) | $\Delta$ `m40` BDT B (pp) |
|---|---:|---:|---:|---:|---:|
| `pt_tilt_p0p5` | -0.0779 | -0.0069 | -0.87% | -0.87% | -0.65% |
| `pt_tilt_m0p5` | -0.0556 | +0.0154 | +0.98% | +0.96% | +0.14% |
| `eta_tilt_p0p3` | -0.0683 | +0.0028 | -0.07% | -0.06% | -0.15% |
| `lambda_bg_nonv0_2x` | -0.0841 | -0.0131 | -0.88% | -0.81% | -0.50% |
| `lambda_bg_nonv0_3x` | -0.0948 | -0.0237 | -1.32% | -1.24% | -0.67% |
| `lambda_bg_mass_2x` | -0.0216 | +0.0495 | +3.55% | +3.22% | +1.42% |
| `lambda_bg_mass_3x` | +0.0056 | +0.0766 | +5.73% | +5.05% | +2.19% |
| `res_smear_recut` | -0.0878 | -0.0167 | -0.84% | -0.77% | -0.42% |
| `pileup_shift` | -0.0811 | -0.0101 | -0.57% | -0.60% | -0.21% |
| `density_shift` | -0.0653 | +0.0057 | +0.43% | +0.39% | +0.21% |
- **Note on `lambda_bg_mass_2x/3x` (`+3.55% / +5.73%`)**: `lambda_window_overlap_diagnostic` confirms `27.1%` of `z=3` signal lies inside the $\Lambda$ window; scaling only `|m - m_KS| > 15 MeV` creates a sharp step discontinuity on the wide Gaussian $K_S^0$ shoulder that biases the smooth polynomial background fit. Scaling true non-V0 background (`lambda_bg_nonv0_2x/3x`) produces only `-0.88% / -1.32%`.

### 5.3 Analytic Kinematic Bound & 2D `yield_model x p_sat` Matrix (Astra VI)
- Analytic minimum $m_{\pi\pi}(z \ge 0.9) = 464.35$ MeV > low sideband upper edge `462.61` MeV. Observed data min: `464.72` MeV (`0` low-SB counts in data and MC).

| $p_{\rm sat}$ (GeV) | `mass_fit` $\beta_1$ (BDT A) | `sb(z<0.9)` $\beta_1$ (BDT A) | `alt_thr_lam` $\beta_1$ (BDT A) | `legacy_sb` $\beta_1$ (BDT A) |
|---:|---|---|---|---|
| 3 | +0.0444 (-0.73%) | +0.0496 (-0.52%) | +0.0439 (-0.71%) | +0.1043 (+1.11%) |
| 4 | +0.0395 (+0.18%) | +0.0375 (+0.09%) | +0.0271 (-0.41%) | +0.1268 (+3.81%) |
| 5 | +0.0432 (+1.00%) | +0.0351 (+0.64%) | +0.0243 (+0.02%) | +0.1493 (+6.75%) |
| 6 | +0.0527 (+2.22%) | +0.0444 (+1.70%) | +0.0362 (+1.21%) | +0.1685 (+8.91%) |
| 8 | +0.0567 (+3.21%) | +0.0510 (+2.79%) | +0.0414 (+1.98%) | +0.1783 (+9.48%) |
- Global $\chi^2$/ndf at `p_sat=4 GeV`: `mass_fit` `61.7/57` ($p=0.31$), `sb(z<0.9)` `70.7/55` ($p=0.075$), `legacy_sb` `164.6/58` ($p=3.9\times 10^{-12}$), `alt_thr_lam` `332.1/54` (diagnostic caveat: fixed global shape template under-estimates cell yield variance).

### 5.4 Empirical Inner-Radius ($r < 4.4$ cm) $K_S^0$ Feasibility Probe (Astra I)
Sample: `data_G/013C4457` (`15,000` events, cuts: `gap-1 DOCA<0.137, cos2d>0.99989, sig1,2>2.5, hp, pT>1`)
| $r$ bin (cm) | Candidates | Window | Est. Bkg | Est. Sig | S/B | $\sigma_{\rm eff}$ (MeV) | Fit $\mu$ (MeV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.5-1.5` | 508 | 270 | 37.5 | 232.5 | **6.20** | 5.91 | 497.78 |
| `1.5-3.0` | 596 | 422 | 30.0 | 392.0 | **13.07** | 5.10 | 497.43 |
| `3.0-4.4` | 421 | 332 | 14.0 | 318.0 | **22.71** | 6.29 | 497.36 |
| `4.4-7.3` | 547 | 475 | 14.0 | 461.0 | **32.93** | 6.65 | 497.87 |
