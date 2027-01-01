# DEVIANT Revision 4 compute report

Paired tagger entries are in BDT / ParT order. Control sensitivities reuse the frozen models, candidates and evaluation thresholds.

## High-momentum disjoint fit

| Candidate selection | Data rows | Simulation rows |
|---|---:|---:|
| total | 582,191 | 1,932,477 |
| geometric_reference | 116,996 | 398,959 |
| valid_z | 115,590 | 395,874 |
| valid_main | 575,617 | 1,915,985 |
| overlapping | 115,533 | 395,735 |
| outside_main | 458,678 | 1,517,165 |
| disjoint_overlap | 0 | 0 |

The 85 sharing cells and 105 outside-reference main cells have zero rows in common. The 136-cell plateau objective is 76.907848 = 25.396056 + 51.511793 (rounded independently). The outside-only value has 47 nominal degrees of freedom and a descriptive tail probability of 0.3017. The largest plateau parameter change after the outside-only refit is 2.98e-08.

| Objective | β₁ | γ | Q(0) | Q minimum | ΔQ |
|---|---:|---:|---:|---:|---:|
| 105-cell conditional | 0.03948 | 0.53016 | 51.511793 | 46.997852 | 4.513941 |
| R3 joint, all main cells | 0.12810 | 0.35705 | 135.488817 | 127.513659 | 7.975157 |
| disjoint_joint | 0.10241 | 0.27116 | 112.266331 | 108.664672 | 3.601659 |
| disjoint_cap_1_over_085 | 0.06578 | 0.12268 | 112.266331 | 110.117786 | 2.148545 |
| disjoint_cap_1p20 | 0.07095 | 0.14075 | 112.266331 | 109.820083 | 2.446248 |
| R3 joint, z < 0.9 | 0.12948 | 0.35850 | 135.204757 | 127.293924 | 7.910832 |
| Disjoint joint, z < 0.9 | 0.10376 | 0.27101 | 111.910033 | 108.399513 | 3.510520 |

The R3 ΔQ contributions from the sharing, overlapping main, and outside main cells are 0.779, 4.360, and 2.836. The conditioned objective uses diagonal cell errors and a fixed spatial map.

Disjoint γ is positive in 43/50 paired bootstraps. Mean 0.1627, SD 0.1893, median 0.1803, and empirical 2.5–97.5% quantiles [-0.2066, 0.3909]. The β₁–γ correlation is 0.8180. γ is lower than in R3 in 45/50 draws, with mean change -0.1189.

Nonpositive reference factors occur in draws 24 (1 pairs), 26 (467 pairs). The positivity influence refit gives 43/50 positive draws and quantiles [-0.1628, 0.3909].

| Model | Replaced region | Total shift [%] | Delta from plateau [pp] | Tracks clipped |
|---|---|---:|---:|---:|
| disjoint_joint | R5_only_replace | +0.7544 / +0.3889 | +0.5794 / +0.5959 | 1,055/7,906 |
| disjoint_joint | all_r44_255_replace | +4.8552 / +4.2273 | +4.6802 / +4.4344 | 6,034/21,190 |
| plateau | R5_only_replace | +0.1750 / -0.2070 | +0.0000 / +0.0000 | 0/7,906 |
| plateau | all_r44_255_replace | +0.1750 / -0.2070 | +0.0000 / +0.0000 | 0/21,190 |
| disjoint_cap_1_over_085 | R5_only_replace | +0.5709 / +0.1959 | +0.3959 / +0.4029 | 263/7,906 |
| disjoint_cap_1_over_085 | all_r44_255_replace | +3.3868 / +3.0552 | +3.2117 / +3.2623 | 2,085/21,190 |
| disjoint_cap_1p20 | R5_only_replace | +0.6341 / +0.2372 | +0.4590 / +0.4442 | 362/7,906 |
| disjoint_cap_1p20 | all_r44_255_replace | +3.7867 / +3.3547 | +3.6116 / +3.5617 | 2,721/21,190 |

## Z-control boundary fits

| Fit inventory | Negative-s fits | Mother-26 yield boundary fits | Minimum s |
|---|---:|---:|---:|
| Z | 4/21 | 2 | -2.3199 |
| nonZ | 0/21 | 0 | 0.5841 |
| sparse | 1/25 | 0 | -0.5091 |
| main | 0/301 | 0 | 0.5258 |

The 4 negative-s Z fits are among the 20 resampled fits. The center and all 20 replicas are included in the mass-yield audit. The reconstructed legacy N₂₆ agrees with its cached value for all 368 fits.

| Z fit | MC optimum yield | MC Hessian yield | Legacy N₂₆ | Original Q/ndf | Fallback Q/ndf |
|---|---:|---:|---:|---:|---:|
| Z_05 | 0 | 1e-06 | 1.2252e+07 | 6.2152e+12/35 | 35.2170/35 |
| Z_16 | 0 | 1e-06 | 9.1977e+06 | 2.5558e+12/36 | 29.7161/36 |

| Sensitivity | Replicas | A center [pp] | A sample SD [pp] | B center [pp] | B sample SD [pp] | Sparse B sample SD [pp] |
|---|---:|---:|---:|---:|---:|---:|
| original | 20 | +2.047 / +1.208 | 16.953 / 15.667 | +0.349 / -0.447 | 6.530 / 6.837 | 6.669 / 6.880 |
| boundary_fallback | 20 | +2.047 / +1.208 | 17.065 / 15.790 | +0.349 / -0.447 | 6.456 / 6.796 | 6.669 / 6.880 |
| eta_merged_highpt | 20 | +2.035 / +1.238 | 17.138 / 15.847 | +0.340 / -0.414 | 6.494 / 6.833 | 6.620 / 6.824 |
| drop_05_16_influence | 18 | +2.047 / +1.208 | 10.932 / 9.344 | +0.349 / -0.447 | 4.616 / 4.643 | 6.669 / 6.880 |

After the fallback, Z_05 has β₁ = -0.852 ± 0.470. Its Switch A Z−nonZ shift is -59.93 / -58.97 pp.

Centered squared-deviation share of the two flagged replicas, expressed as fractions.

- Switch A gives 0.5930 / 0.6441.
- Switch B gives 0.5198 / 0.5515.

| Parameters | Laplace Q | Hartlap Q | Ledoit–Wolf Q |
|---|---:|---:|---:|
| 57 | 241.939 | 103.719 | 111.650 |
| 56 | 241.939 | 104.213 | 111.364 |

The central prior pin is `s[2,5,2]` at width 0.001. Of the 200 bootstrap fits, 66 pin at least one factor and 15 pin this factor.

## Unified toy coverage

| Tagger | Interval | 68% hits | 95% hits | RMS [pp] | Mean half-width 68% / 95% [pp] |
|---|---|---:|---:|---:|---:|
| BDT | none | 44/240 | 50/240 | 3.058 | 0.274 / 0.537 |
| BDT | none_same_width_as_A | 230/240 | 240/240 | 3.058 | 7.101 / 15.007 |
| BDT | A_stat | 153/240 | 232/240 | 5.502 | 5.631 / 12.367 |
| BDT | A_full | 190/240 | 239/240 | 5.502 | 7.101 / 15.007 |
| BDT | B_stat | 149/240 | 219/240 | 2.773 | 2.350 / 5.161 |
| BDT | B_full | 174/240 | 232/240 | 2.773 | 2.921 / 6.185 |
| BDT | U_stat | 159/240 | 228/240 | 17.507 | 17.097 / 37.549 |
| BDT | U_full | 168/240 | 230/240 | 17.507 | 18.672 / 40.349 |
| ParT | none | 43/240 | 52/240 | 2.854 | 0.232 / 0.455 |
| ParT | none_same_width_as_A | 230/240 | 240/240 | 2.854 | 6.406 / 13.517 |
| ParT | A_stat | 158/240 | 232/240 | 4.820 | 5.016 / 11.015 |
| ParT | A_full | 194/240 | 240/240 | 4.820 | 6.406 / 13.517 |
| ParT | B_stat | 148/240 | 219/240 | 2.732 | 2.407 / 5.286 |
| ParT | B_full | 179/240 | 232/240 | 2.732 | 2.961 / 6.280 |
| ParT | U_stat | 161/240 | 229/240 | 16.755 | 16.706 / 36.689 |
| ParT | U_full | 177/240 | 231/240 | 16.755 | 18.124 / 39.213 |

| Tagger | Four common-shift 68% counts | Four common-shift 95% counts |
|---|---|---|
| BDT | 190 / 207 / 130 / 159 | 239 / 239 / 230 / 233 |
| ParT | 194 / 214 / 137 / 163 | 240 / 239 / 231 / 233 |

Thirty-nine affected x86 inner replicas were rescored in 28 of 76 paired toys. None of the 76 paired null centers were affected. The regression plots use injected track loss, and the table gives the sensitivity to also including the F5 extra-track contribution.

| Tagger | Branch | Loss-only slope | With F5 extra-track term | Envelope hits before / after |
|---|---|---:|---:|---:|
| BDT | p4_A | 0.8411 | 0.8273 | 72/76 and 72/76 |
| BDT | p4_B | 0.4566 | 0.4539 | 55/76 and 55/76 |
| BDT | nom_A | 2.1947 | 2.1413 | 61/76 and 61/76 |
| ParT | p4_A | 0.8093 | 0.8150 | 73/76 and 73/76 |
| ParT | p4_B | 0.4950 | 0.4961 | 57/76 and 57/76 |
| ParT | nom_A | 2.1495 | 2.1758 | 60/76 and 60/76 |

The BDT A median toy width divided by the null standard deviation changes from 1.4844 to 1.4819.

The toy JSON contains all eight interval rows, their family checks, the case-by-case paired responses, and the precise arrays used by the three figures.
