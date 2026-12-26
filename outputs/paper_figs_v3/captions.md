# DEVIANT paper figures v3 — captions (Stage 2C, Paper Freeze version, 2026-12-21)

All figures: CMS 2016 Open Data (13 TeV) DoubleMuon golden-JSON data and the LO Drell–Yan (MadGraph MLM) GEANT4 MiniAOD
simulation; K_S0 selection frozen in `configs/ks_cuts_0b.json`; calibration interface `outputs/stage2/calibration_interface_v2p2`
(frozen read-only 2026-12-19). Taggers: joint 5-seed LightGBM and ParT with 3D DOCA inputs, frozen since Stage 1B (not retrained).
Main calibration model: per-track ln p_T slope bounded at p_sat = 4 GeV ("bounded"); the unbounded ln p_T slope is shown only as a
stress test. Review history is kept here and in `outputs/stage2/stage2c_report.md`, not inside the figures. Numbers marked "post-hoc"
come from diagnostics made after all results were known (`outputs/stage2c/{paired_null,fourfold_closure,method_diag_z09,freeze_facts}.json`);
none of them changes a central value or a budget item.

## Figure 1a — `fig1a_calibration_sf_map.pdf`

Data/MC track-reconstruction scale factor measured with K_S0 → π+π− legs. (a–c) Scale factor at p_T = 2 GeV versus probe-leg |d0| in the
three radial gaps (r = 4.4–7.3, 7.3–10.2, 10.2–25.5 cm) and three |η| bands; S ≡ 1 by construction in the reference region (shaded).
(d) Fitted ln p_T slopes β1–β3 with total uncertainty (statistical ⊕ fit-vs-sideband yield method), bounded (filled) and unbounded
(open). (e) β1 for the four template choices built from the 60 Gate 0 files (thirds {0,1}, {0,2}, {1,2}, {0,1,2}) and for the main
template set ({0,1} + 180 new LO files, red); the quoted σ(β1) split is the data-only (0.030) and template-only (0.024) bootstrap
spread of the main fit. (f) Saturation scan: β1 refitted for p_sat = 3, 4, 5, 6, 8 GeV and unbounded (top), and the resulting
Data/MC ε_S − 1 at ε_B = 10⁻³ for m_S = 40 GeV (bottom). (g) K_S0 double ratio versus local track density n, with the linear
extrapolation used for n ≥ 12. (h) Per-cell spatial map factors before and after empirical-Bayes shrinkage; τ is the fitted
between-cell spread.

Two cells in (a) and (c) lie about 4σ below 1 with a large deviation: 0.70 ± 0.07 (r = 4.4–7.3 cm) and 0.74 ± 0.06 (r = 10.2–25.5 cm). They hold only
0.5% and 0.2% of the m_S = 40 GeV signal-jet tracks. (A third cell is also 4σ from 1, but by 3% only: 0.968 ± 0.008.) The 57 binned factors as a
set are not compatible with 1: χ² = 168 from their own errors, 242 with the full fit covariance. The headline shift near zero is therefore a
cancellation between cells and slopes, not the absence of Data/MC differences; with β1 = 0 the m_S = 40 GeV LightGBM centre would be −1.7%.

The sideband-yield β1 in (d) (0.127, against 0.039 from the mass fits) comes from an isotropy fit that does not describe the data: χ² = 164.6 / 58
(p ≈ 4×10⁻¹²). Three reference cells with z = max(p_T1, p_T2)/(p_T1 + p_T2) ≥ 0.9 cause this: their low-mass sideband is empty (0 candidates in data
and in simulation) and 73% (data) / 51% (simulation) of their high-mass sideband is compatible with Λ → pπ. Post-hoc, without the three cells the two
methods agree (0.041 and 0.038). The K_S0 selection and the frozen method uncertainty are unchanged.

Review history: the bounded 4 GeV model became the main model after the Stage 2 external review (a post-review physics choice, not
pre-registered); with the Stage 2A/2B templates ({0,1} only) β1 was 0.109 ± 0.057 (bounded), and the template-set scan in (e) shows
that this value was a template-statistics fluctuation.

## Figure 1b — `fig1b_extrapolation_closure.pdf`

Held-out validation and MC–MC closure of the calibration. (a) 18 inner-|d0| tasks: models fitted on odd events predict the K_S0 yield
ratio above an |d0| threshold in even events; tick labels give the |d0| threshold (row 1) and radial gap (row 2), each group holds three
|η| bands. (b) 9 p_T tasks: fit on legs with p_T < 4 GeV, predict probes with p_T ≥ 4 GeV. (c) 9 leave-one-gap-out tasks. Markers:
bounded model (●), unbounded (△), constant scale factor without |d0| / p_T shape (□), no calibration S = 1 (×). (d) Pull RMS per task
class; the band is the central 68% interval of the RMS for unit-Gaussian pulls with the effective number of independent tasks N_eff.
The p_T tasks show no gain over no calibration (1.12 vs 1.03). (e) Symmetric MC–MC closure of the fitted slopes: "null" uses the
60-file sample as pseudo-data and the new files as templates, "swap" uses 40 new files as pseudo-data and the rest as templates; their
mean is the closure bias. Post-hoc four-fold closure (null plus three folds of 60 new files each): β1 = −0.071, −0.041, +0.086, +0.071, mean
+0.011 ± 0.039; m_S = 40 GeV LightGBM −4.7, −3.5, +5.5, +4.1%, mean +0.4 ± 2.6% (folds share templates, so the errors are approximate). (f) The same closure propagated to the tagger efficiency at ε_B = 10⁻³; the bar is the mean of the two
replica standard deviations.

Review history: the main fit has ndf = 78 (71 in Stage 2A/2B) because the larger template sample populates more cells.

## Figure 2 — `fig2_3d_coverage.pdf` (unchanged since 2026-12-17)

Coverage of signal-jet tracks by the K_S0 calibration in (r, |d0|, p_T). (a, b) Truth-matched tracks of m_S = 40 and 15 GeV signal
jets in production radius versus u = p_T|d0| / (u_max(r) r); hatched cells (R5) contain at least 10 data K_S0 legs, dotted cells (R3)
none; R1 / R4 lie outside the K_S0 selection range 4.4–25.5 cm. (c) Five-region split of all stored signal-jet tracks. (d) Summary of
the 3D coverage.

## Figure 3 — `fig3_tagger_shift_budget.pdf`

Downstream effect on the taggers. (a, b) Relative signal-efficiency loss per 1% uniform track loss at ε_B = 10⁻³ versus the track-loss
correlation ρ, for LightGBM, ParT and an explicit ≥ 5-track vertex, averaged over 16 (m_S = 40) or 24 (m_S = 15) hash salts with
the salt standard error as band; solid: whole jet as one correlation group, dashed: groups of jet × gap × map cell. Base 1.0 (no
pre-drop). (c) Contribution of the five track regions to Δε_S/ε_S, split by cτ. (d, e) Data/MC efficiency ratio − 1 at ε_B = 10⁻³
after a 0.85 pre-drop, with the bounded main model (slope switch A); thick bars: bootstrap 16–84% interval (200 replicas), thin bars:
total; hatched: items outside the bootstrap (added in quadrature to the total, except the B − A line, which is listed separately).
The bottom row is the linear extrapolation of the 0.95 / 0.90 / 0.85 results to base 1.0. The yield-method item (5.0% for m_S = 40 GeV LightGBM) is
the frozen value and a conservative upper bound: it is driven by the three z ≥ 0.9 cells described under Fig. 1a (post-hoc, without them it
is 1.4% if only β1 is replaced and 0.2% if the main fits are redone consistently, for a total of about ±6.0% or ±5.8%; these numbers are a diagnostic
and are not used). The ±2.3% absolute track efficiency is the value CMS quotes for
2016 data in the W + charm measurement (arXiv:1811.10021, Eur. Phys. J. C 79 (2019) 269, from the ratio of four-body to two-body D0 decays); that paper
does not state it per track and does not discuss displaced tracks, so applying it to every track with full correlation is a modelling choice of this
work. Tracks with p_T ≥ 4 GeV (47.5% of the matched r ≥ 4.4 cm tracks for m_S = 40 GeV, 21.0% above 8 GeV; 30.4% and 12.4% of all tracks) are covered
by the saturation assumption and the 3–8 GeV envelope, not corrected by the calibration; the unbounded centre lies 4.4 points above the bounded one,
1.4 points outside the saturation item but inside the total. Slope switch B (no slope for r < 4.4 cm) gives −1.5% ± 4.5% (LightGBM). (f) Data/MC ε_B ratio at the 10⁻² threshold
in Z → μμ jets for two generators (LO MadGraph MLM and aMC@NLO), labelled as generator dependence.

Review history: the Stage 2A/2B headline of +8.7% came from the template-statistics fluctuation shown in Fig. 1a (e); with the
template set of Stage 2C the result is +0.2% (LightGBM) and −0.2% (ParT) with a total envelope of about ±7.5%.

## Figure 4 — `fig4_toy_coverage_benchmark.pdf`

Out-of-model toy benchmark (T5), m_S = 40 GeV, 240 toys in six truth families (40 each): F1 single step in r or |d0|, F2 per-layer
offsets, F3 p_T dependence, F4 random blocks, F5 correlated loss plus the measured extra real-data tracks, F6 flat inner deficit.
Each toy reweights the MC pseudo-data, draws its own Poisson realisation of pseudo-data and templates, and is calibrated with the frozen
v2p2 procedure (k = 0) plus K = 8 bootstrap replicas (σ_toy = their standard deviation, Student t with 7 degrees of freedom). (a)
Coverage of |pred − truth| < half-width at 68% (filled) and 95% (open), binomial errors, for: no calibration with the MC statistical
error (none MC σ) and with the half-widths of the bounded full interval (none same σ); bounded model with σ_toy only (stat) and with
the closure-bias and saturation items added (full); slope switch B; unbounded stress model. (b) 68% coverage per family. (c) Paired
calibration response: prediction of a toy minus the prediction of a calibration of the same Poisson realisation without injected deviation (76
pairs, both on x86_64; 11 / 10 / 10 / 10 / 10 / 25 pairs in F1–F6), versus the injected truth. The subtraction removes the offset (−4.2 ± 0.4%) that
all toys share. Solid line: bounded model, free-intercept slope 0.84 ± 0.08 (0.71 ± 0.09 with equal family weights; ParT 0.81 ± 0.07 and 0.71 ± 0.09).
Dotted line: unbounded model, slope 2.2 ± 0.2 (ParT 2.1 ± 0.2), i.e. it amplifies an injected deviation about twofold. Band: closure ⊕ saturation
(2.9% ⊕ 3.0% = 4.2%) around the diagonal, which contains 72 of the 76 pairs; 68% / 95% of the response errors are below 1.1% / 4.0%. (d) RMS(pred −
truth), median σ_toy and RMS(truth) (= the error of applying no correction). (e) Truth at base 0.90 and 0.95 versus base 0.85. (f)
Relative uncertainty of a signal count N_sig (exact Poisson 68% interval) compared with the calibration envelopes and the toy RMS; the
envelope dominates above N_sig ≈ 180 (m_S = 40) and ≈ 100 (m_S = 15); below these counts the Poisson term is larger. For scale, arXiv:2409.10806 reports 3 observed events for an
expected background of 3.34 ± 1.28, a regime in which counting statistics dominate any envelope shown. (g) Total calibration envelope
(bars) and |central shift| (ticks) compared with the 4–14% "GNN modeling" uncertainty on the signal yields of arXiv:2409.10806 (order of magnitude
only; obtained there by varying the GNN scores by the measured difference between data and QCD multijet simulation). (h) Pull
distribution of the bounded full interval and of "none, same σ".

Limits of this test: (i) all toys share one pseudo-data sample and one template sample. If their common offset is replaced by that of the other
three closure folds, the 68% coverage of the bounded full interval is 0.79 / 0.86 / 0.54 / 0.66 (mean 0.71) and the 95% coverage 1.00 / 1.00 / 0.96 /
0.97 (mean 0.98), so on average the coverage is close to nominal, not conservative. (ii) The full interval of the toys contains σ_toy, closure and
saturation, but not the yield-method (5.0%) and absolute-scale (3.2%) items of the real budget. (iii) "None, same σ" covers more (0.96 / 1.00): the
toys test the self-consistency of the calibration and that its response error stays inside the envelope; they do not show that a calibration is
necessary. The statistical interval alone is wide by about √2, because the bootstrap acts on top of each toy's own Poisson realisation (σ_toy / sd of
the null predictions = 1.48); with σ_toy/√2 and the common offset removed it covers 0.68 / 0.95. (iv) For slope switch B the spread of the null
predictions is smaller (1.5% against 3.5%), but the response is weaker (0.46 ± 0.04 against 0.84 ± 0.08): a bias–variance trade-off. In F6 the slope
of A (1.17) contains a compensation, because A also applies β1 to r < 4.4 cm tracks, where the injected truth is 1; B gives 0.45.

Notes: the toy calibrations (2160 = 240 × 9) were computed on an ARM64 Mac mini (macOS 15, same Python package versions as the
x86_64 laptop); 704 of them were also computed on the laptop: β1 differs by 0.10σ RMS and the predicted Δε_S by 0.08–0.10 σ_toy RMS
(floating-point differences), see `logs/stage2c/mac_toys_validation*.json`. The cell-use rule is discontinuous: a last-digit difference can switch a
near-empty cell in or out of the fit; the largest single change of the bounded β1 in the 704 pairs is 0.09.

Review history: the Stage 2B statement that "nominal under-coverage is a methodological finding" is withdrawn (it came from a toy
construction in which noise and calibration shared their origin); the toys were redone with six families, including F6, and the two
"none" baselines requested by the review. Panel (c) first showed the 240 unpaired toys with a least-squares slope through the origin (1.02); that
number absorbed the common offset and is withdrawn together with the statement that the response is not attenuated (free-intercept slope of the same
points: 0.55 ± 0.09). The wording "conservative" for the full interval is withdrawn for the reason given in (i). The label of (g) was corrected on
12-21: the 4–14% is an uncertainty on signal yields, not a score difference. The N = 3 line and the Gaussian 1/√N curve of the earlier version of panel (f) were removed.
