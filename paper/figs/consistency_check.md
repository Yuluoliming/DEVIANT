# Consistency check: paper/figs against the frozen v3 figures

Produced by `paper/figs/check_figs.py`. Overall: **PASS**; 15294 data elements compared one by one, tolerance 1e-12.

## Frozen v3 code re-run in memory vs frozen PNG files

| figure | same size | largest pixel difference |
|---|---|---|
| fig1a_calibration_sf_map | True | 0 |
| fig1b_extrapolation_closure | True | 0 |
| fig2_3d_coverage | True | 0 |
| fig3_tagger_shift_budget | True | 0 |
| fig4_toy_coverage_benchmark | True | 0 |

## Data elements per panel

| v3 panel | new panel | elements v3 / new / matched | largest difference | result |
|---|---|---|---|---|
| fig1a_calibration_sf_map[0] | fig02_track_factors(a) | 38 / 38 / 38 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[1] | fig02_track_factors(b) | 145 / 145 / 145 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[2] | fig02_track_factors(c) | 163 / 163 / 163 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[3] | fig02_track_factors(d) | 13 / 13 / 13 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[4] | fig03_calibration_checks(a) | 22 / 22 / 22 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[5] | fig03_calibration_checks(b1) | 13 / 13 / 13 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[6] | fig03_calibration_checks(b2) | 25 / 25 / 25 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[7] | fig03_calibration_checks(c) | 104 / 104 / 104 | 0.0e+00 | ok |
| fig1a_calibration_sf_map[8] | fig03_calibration_checks(d) | 577 / 577 / 577 | 0.0e+00 | ok |
| fig1b_extrapolation_closure[0] | fig04_heldout(a) | 76 / 76 / 76 | 0.0e+00 | ok |
| fig1b_extrapolation_closure[1] | fig04_heldout(b) | 40 / 40 / 40 | 0.0e+00 | ok |
| fig1b_extrapolation_closure[2] | fig04_heldout(c) | 40 / 40 / 40 | 0.0e+00 | ok |
| fig1b_extrapolation_closure[3] | fig04_heldout(d) | 16 / 16 / 16 | 0.0e+00 | ok |
| fig1b_extrapolation_closure[4] | fig05_closure(a) | 37 / 37 / 37 | 0.0e+00 | ok |
| fig1b_extrapolation_closure[5] | fig05_closure(b) | 33 / 33 / 33 | 0.0e+00 | ok |
| fig2_3d_coverage[0] | fig01_coverage(a) | 5861 / 5861 / 5861 | 0.0e+00 | ok |
| fig2_3d_coverage[1] | fig01_coverage(b) | 5597 / 5597 / 5597 | 0.0e+00 | ok |
| fig2_3d_coverage[4] | fig01_coverage(c) | 12 / 12 / 12 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[0] | fig06_track_loss(a) | 127 / 127 / 127 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[1] | fig06_track_loss(b) | 127 / 127 / 127 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[2] | fig06_track_loss(c) | 13 / 13 / 13 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[3] | fig07_budget(a) | 73 / 73 / 73 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[4] | fig07_budget(b) | 73 / 73 / 73 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[5] | fig06_track_loss(d) | 21 / 21 / 21 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[0] | fig08_pseudoexperiments(a) | 50 / 50 / 50 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[1] | fig08_pseudoexperiments(b) | 25 / 25 / 25 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[2] | fig08_pseudoexperiments(c) | 89 / 89 / 89 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[3] | fig08_pseudoexperiments(d) | 12 / 12 / 12 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[4] | fig10_pseudoexperiments_app(a) | 482 / 482 / 482 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[5] | fig09_scale(a) | 1009 / 1009 / 1009 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[6] | fig09_scale(b) | 17 / 17 / 17 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[7] | fig10_pseudoexperiments_app(b) | 364 / 364 / 364 | 0.0e+00 | ok |

The v3 table panel fig2 (d) is Table II of the paper; its colour bar is axes 2 and its legend axes 3 of that figure.

## Layout of the new figures

| figure | width [in] | smallest type [pt] | text outside canvas | overlapping text |
|---|---|---|---|---|
| fig01_coverage | 7.0 | 7.6 | 0 | 0 |
| fig02_track_factors | 7.0 | 7.6 | 0 | 0 |
| fig03_calibration_checks | 7.0 | 7.6 | 0 | 0 |
| fig04_heldout | 7.0 | 7.6 | 0 | 0 |
| fig05_closure | 7.0 | 7.6 | 0 | 0 |
| fig06_track_loss | 7.0 | 7.6 | 0 | 0 |
| fig07_budget | 7.0 | 7.6 | 0 | 0 |
| fig08_pseudoexperiments | 7.0 | 7.5 | 0 | 0 |
| fig09_scale | 7.0 | 7.6 | 0 | 0 |
| fig10_pseudoexperiments_app | 7.0 | 7.6 | 0 | 0 |

Type sizes are nominal sizes at print width; subscripts and superscripts are typeset smaller, as in the text.
