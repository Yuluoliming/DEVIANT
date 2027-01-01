# DEVIANT Revision 5 audit

## PRD Figure 13

Panel (a) uses the track-loss injection at 15%, 10%, and 5% removal. Panel (b) and coverage use the full injected truth. The fixed F5 extra-track shifts are -0.6021868 pp for BDT and +0.3489314 pp for ParT.

| BDT difference | F5 mean before → after [pp] | F5 RMS before → after [pp] | F5 sign flips | All-toy mean before → after [pp] | All-toy RMS before → after [pp] |
|---|---:|---:|---:|---:|---:|
| 10% − 15% | +0.522 → -0.080 | 0.534 → 0.139 | 29/40 | +0.166 → +0.065 | 0.359 → 0.291 |
| 5% − 15% | +0.748 → +0.146 | 0.756 → 0.183 | 4/40 | +0.106 → +0.006 | 0.847 → 0.793 |

## Paired response

| Tagger | Pairs | A slope | B slope | A−B | SE | Two-sided p | HC3 SE | Bootstrap 95% | A−B with F5 term |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| BDT | 76 | 0.841 | 0.457 | +0.385 | 0.054 | 5.261e-10 | 0.080 | [+0.274, +0.514] | +0.373 |
| BDT | 51 | 0.550 | 0.456 | +0.094 | 0.041 | 0.02741 | 0.064 | [-0.001, +0.199] | +0.087 |
| ParT | 76 | 0.809 | 0.495 | +0.314 | 0.044 | 4.097e-10 | 0.066 | [+0.223, +0.421] | +0.319 |
| ParT | 51 | 0.573 | 0.504 | +0.069 | 0.033 | 0.04391 | 0.049 | [-0.003, +0.150] | +0.072 |

The Switch A slopes within F6 are 1.172 ± 0.118 (BDT) and 1.050 ± 0.106 (ParT). The percentile intervals use 30,000 fixed-seed, family-stratified draws.

## Point-prediction RMS and statistical coverage

| Tagger | Prediction | Fold 0 [pp] | Fold 1 [pp] | Fold 2 [pp] | Fold 3 [pp] |
|---|---|---:|---:|---:|---:|
| BDT | none | 3.058 | 3.058 | 3.058 | 3.058 |
| BDT | A | 5.502 | 4.744 | 7.626 | 6.486 |
| BDT | B | 2.773 | 2.791 | 4.036 | 3.408 |
| ParT | none | 2.854 | 2.854 | 2.854 | 2.854 |
| ParT | A | 4.820 | 4.108 | 6.471 | 5.664 |
| ParT | B | 2.732 | 2.708 | 3.669 | 3.260 |

| Tagger | Fold 0 B−uncalibrated RMS [pp] | Bootstrap 95% [pp] | A squared mean / MSE | A demeaned RMS [pp] | Paired null mean [pp] | A Fold 0 closure [pp] | Debiased hits, 68% / 95% |
|---|---:|---|---:|---:|---:|---:|---|
| BDT | -0.285 | [-0.575, +0.005] | 46.9% | 4.010 | -4.233 | -4.723 | 162/240 / 227/240 |
| ParT | -0.122 | [-0.411, +0.168] | 44.0% | 3.605 | -3.457 | -3.934 | 164/240 / 225/240 |

## Appendix D counts

The x86 inventory has 704 files spanning 79 toy IDs. Three excluded IDs (50, 90, 130) account for 20 files. The paired set has 684 fits, including 76 toy centers and 608 inner replicas. There are 39/704 affected files in the inventory and 39/608 affected paired inner replicas, spanning 28/76 toys. The null centers have 0/76 affected.

The BDT Switch A width-to-null-SD ratio is 1.482, with 95% bootstrap interval [+1.261, +1.827].
The 50 high-pT draws span 81–85 reference z cells and 103–109 outside-reference main cells.

| Tagger | Interval | 68% flat → unity | 95% flat → unity |
|---|---|---:|---:|
| BDT | A_full | 190 → 190 | 239 → 239 |
| BDT | A_stat | 153 → 153 | 232 → 232 |
| BDT | B_full | 174 → 174 | 232 → 232 |
| BDT | B_stat | 149 → 150 | 219 → 219 |
| ParT | A_full | 194 → 195 | 240 → 240 |
| ParT | A_stat | 158 → 158 | 232 → 232 |
| ParT | B_full | 179 → 179 | 232 → 232 |
| ParT | B_stat | 148 → 147 | 219 → 219 |

## Z-control nonnegativity

The MC mother-26 yield flags select `Z_05` and `Z_16`. The remaining negative-scale fits were reoptimized with a zero lower bound on the scale parameters. The re-scored replicas have zero lower survival clips for both switches.

| Scheme | Switch | Tagger | 20-replica SD before → after [pp] | 25-draw equal-statistics SD before → after [pp] |
|---|---|---|---:|---:|
| boundary_fallback | A | BDT | 17.065 → 17.048 | 16.983 → 16.985 |
| boundary_fallback | A | ParT | 15.790 → 15.777 | 15.439 → 15.439 |
| boundary_fallback | B | BDT | 6.456 → 6.434 | 6.669 → 6.669 |
| boundary_fallback | B | ParT | 6.796 → 6.783 | 6.880 → 6.879 |
| eta_merged_highpt | A | BDT | 17.138 → 17.137 | 16.932 → 16.932 |
| eta_merged_highpt | A | ParT | 15.847 → 15.849 | 15.389 → 15.389 |
| eta_merged_highpt | B | BDT | 6.494 → 6.493 | 6.620 → 6.620 |
| eta_merged_highpt | B | ParT | 6.833 → 6.835 | 6.824 → 6.824 |

| Scheme | Replica | BDT B before [pp] | After [pp] | Change [pp] |
|---|---|---:|---:|---:|
| boundary_fallback | Z_12 | -5.073 | -5.323 | -0.250 |
| boundary_fallback | Z_17 | +4.351 | +3.915 | -0.436 |
| boundary_fallback | sparse_14 | -0.908 | -1.214 | -0.306 |
| eta_merged_highpt | Z_17 | +4.470 | +4.455 | -0.015 |
