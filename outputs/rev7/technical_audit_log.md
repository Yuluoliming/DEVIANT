# DEVIANT — Technical & Software Audit Log (Archived from Revisions 1–7)

This file consolidates low-level implementation, numerical-platform, and historical bug-fix records moved out of the main text of `paper/main.tex` to improve scientific readability. All underlying JSON outputs and regression tests remain in the repository.

## 1. Missing High-Density Extrapolation Anchor (Revision 3)
- In sparse control subsets (`Z`-only: 21/21 fits; equal-statistics non-Z downsamples: 25/25 fits; pseudo-experiments: 0/240 central fits, 102/1,920 inner bootstrap fits), the reference density bin `10 <= n < 12` fell below the 30-yield threshold, leaving its extrapolation anchor undefined (`NaN`).
- An early diagnostic script propagated `NaN` into survival probabilities `a` for `n >= 12`; the comparison `vi < a` evaluated to `False`, deterministically dropping 10,475 tracks across 2,277 signal jets and creating a spurious `-12.41%` (BDT) / `-11.59%` (ParT) shift in the `Z`-only check when all other factors were unity.
- Fix (`scripts/rev3/rev3_safe_iface.py`): enforce strict finiteness and apply the `flat_nearest` fallback (extending the nearest valid density bin with `gamma_g = 0`). Sensitivity check (`missing_to_unity`) alters only ParT switch-A 68% full-interval hits from 194 to 195 out of 240. Regression tests: `tests/test_rev3.py`.

## 2. Sparse-Fit Boundary Denominator & Negative-`s` Audit (Revisions 4–5)
- In two of the 20 low-statistics `Z`-only bootstrap replicas (`Z_05`, `Z_16`), simulated mother bin 26 (`pT >= 10 GeV`, `1.6 <= |eta| < 2.4`) hit the zero-yield boundary; the frozen mass-fit Hessian guard step (`1e-6`) substituted for the zero yield without raising a boundary flag, inflating normalizations and `chi2/ndf`.
- Neither full non-Z fits (0/21) nor main-calibration fits (0/301) suffer this failure.
- Fix (`scripts/rev4/rev4_z_boundary_audit.py`, `scripts/rev5/rev5_z_nonneg.py`): propagate the boundary flag, apply mother-bin normalization fallback, and verify a non-negative `s >= 0` refit on flagged replicas (changing switch-B 20-replica SD by at most `0.022224 pp`). Regression tests: `tests/test_rev4.py`, `tests/test_rev5.py`.

## 3. Set-2 HLT Omission & Clean Set-1 Z vs non-Z Audit (Revision 7)
- `src/deviant/skim_ks2c.py` (lines 16, 285) streamed the additional 1,585,146 set-2 MC `K^0_S` candidates without HLT trigger branches, setting `z_pass = False` uniformly.
- Consequently, the Revision 2–6 `Z` vs `non-Z` split mistakenly placed ~195,000 set-2 `Z -> mumu` candidates inside `"non-Z"` while leaving `"Z-only"` with set-1 templates only. The **main inclusive calibration is unaffected** because it uses all inclusive MC templates regardless of `z_pass`.
- Fix (`scripts/rev7/rev7_z_set1.py`, `outputs/rev7/rev7_z_set1.json`): restrict both `Z` and `non-Z` MC strictly to set 1 (`data/stage2/ks_mc01.parquet`, 347,331 candidates, `42,729` with `z_pass = True`, 12.30%, matching data).

## 4. x86 Paired Pseudo-Experiment Inventory & Cross-Platform Check (Revisions 4–5)
- Of 704 saved Windows x86 calibration files covering 79 toy indices, 684 files (76 indices × 9 fits = 76 centers + 608 inner replicas) form the complete paired set; 20 files belong to three incomplete indices (`50`, `90`, `130`).
- Affected missing-density replicas: `39/704` inventory files (`39/608` paired inner replicas across 28 pairs; `0/76` null centers).
- Mac ARM64 vs Windows x86 cross-platform checks (704 paired files) showed ~`0.08–0.10 sigma_toy` floating-point cell-selection differences; all 240 main pseudo-experiments were run homogeneously on Mac ARM64, and all 76 paired zero-injection checks homogeneously on Windows x86.

## 5. Exact Table XIV Asterisk Correction & `582,191` vs `506,625` Count Reconciliation (Revision 7)
- In `outputs/rev2/rev2_holdout_highpt.json`, `kept_tasks = [0, 1, 3, 4, 8]` and `failed_by_task = [0, 0, 1, 0, 0, 3, 7, 4, 0]`. Table XIV previously mislabeled Task 8 with `*` instead of Task 6; all RMS values, `nu_eff`, and `p` values in Table V and Fig. 6(d) were already computed from `{0, 1, 3, 4, 8}`.
- Candidate count reconciliation: `data/stage1/ks_data.parquet` holds `2,126,262` raw candidates (`2,056,262` golden). After the frozen `sel10` geometric and `pT > 1 GeV` leg selection (post-DOCA dedup), `582,191` data candidates remain (`1,932,477` in MC). Restricting to the signal window (`|m - m_KS| < 25 MeV`) plus sidebands (`35 < |m - m_KS| < 60 MeV`) yields `506,625` data candidates (`415,748` window + `90,877` sideband) and `75,566` in the exclusion gaps/tails.

## 6. Revision 6 Post-Result Diagnostics
- Full records of the two-layer 2D+3D occupancy gate (748 cells vs 771 3D-only), within-cell `u <= 1` kinematic control, 8-salt disjoint high-`pT` replacement, 16-/24-draw track-removal sensitivity, covariance `F`-reference / leave-one-out checks, 76-pair same-width controls, and archived `with_F5` regressions are in `outputs/rev6/rev6_report.md` and `outputs/rev6/rev6_compute_summary.json`.
