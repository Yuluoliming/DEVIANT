# Consistency check: paper_ml4ps/figs against the frozen v3 figures

Produced by `paper_ml4ps/figs/check_ml4ps_figs.py`. Overall: **PASS**; 6190 data elements compared one by one, tolerance 1e-12.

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
| fig2_3d_coverage[0] | fig1_coverage(a) | 5861 / 5861 / 5861 | 0.0e+00 | ok |
| fig2_3d_coverage[4] | fig1_coverage(b) | 12 / 12 / 12 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[0] | fig2_loss_budget(a) | 127 / 127 / 127 | 0.0e+00 | ok |
| fig3_tagger_shift_budget[3] (9 of 15 rows) | fig2_loss_budget(b) | 51 / 51 / 51 | 1.8e-15 | ok |
| fig4_toy_coverage_benchmark[2] | fig3_pseudoexperiments(a) | 89 / 89 / 89 | 0.0e+00 | ok |
| fig4_toy_coverage_benchmark[0] | fig3_pseudoexperiments(b) | 50 / 50 / 50 | 0.0e+00 | ok |

## Layout of the new figures

| figure | width [in] | smallest type [pt] | text outside canvas | overlapping text |
|---|---|---|---|---|
| fig1_coverage | 5.5 | 7.5 | 0 | 0 |
| fig2_loss_budget | 5.5 | 7.6 | 0 | 0 |
| fig3_pseudoexperiments | 5.5 | 7.6 | 0 | 0 |

Type sizes are nominal sizes at print width; subscripts and superscripts are typeset smaller, as in the text.
