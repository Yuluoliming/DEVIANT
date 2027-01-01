# DEVIANT Revision 3 compute report

## Density anchor audit

| Inventory | Affected fits | Total fits | Gap 1 / 2 / 3 |
|---|---:|---:|---|
| Z_only | 21 | 21 | 21 / 21 / 21 |
| nonZ_only | 0 | 21 | 0 / 0 / 0 |
| downsample | 25 | 25 | 25 / 25 / 25 |
| main | 0 | 301 | 0 / 0 / 0 |
| null | 0 | 41 | 0 / 0 / 0 |
| swap | 0 | 41 | 0 / 0 / 0 |
| toys | 102 | 2160 | 2 / 101 / 3 |

Legacy comparison rejected 10,475 tracks in 2,277 jets. With other factors set to unity those removals alone shift BDT and ParT by -12.41% and -11.59%.

| Density rule | Switch | BDT Z−non-Z [pp] | ParT Z−non-Z [pp] |
|---|---|---:|---:|
| flat_nearest | A | +2.047 ± 16.953 | +1.208 ± 15.667 |
| flat_nearest | B | +0.349 ± 6.530 | -0.447 ± 6.837 |
| missing_to_unity | A | +1.761 ± 16.881 | +1.058 ± 15.547 |
| missing_to_unity | B | +0.199 ± 6.410 | -0.532 ± 6.691 |
| no_high_density | A | +1.802 ± 16.866 | +1.075 ± 15.528 |
| no_high_density | B | +0.239 ± 6.369 | -0.502 ± 6.658 |

| Density rule | Mode and tagger | Downsample mean ± sample SD [pp] | q16 / q50 / q84 [pp] | Exceedances |
|---|---|---:|---|---:|
| flat_nearest | full lgbm_joint_B | +0.263 ± 6.669 | -4.270 / +1.087 / +6.735 | 25/25 |
| flat_nearest | full part_joint_B | -0.389 ± 6.880 | -5.119 / +0.577 / +6.083 | 24/25 |
| flat_nearest | f_only lgbm_joint_B | +0.679 ± 1.198 | -0.338 / +0.772 / +2.087 | 7/25 |
| flat_nearest | f_only part_joint_B | +0.462 ± 1.106 | -0.365 / +0.341 / +1.807 | 12/25 |
| no_high_density | full lgbm_joint_B | +0.243 ± 6.639 | -4.620 / +0.946 / +6.682 | 25/25 |
| no_high_density | full part_joint_B | -0.404 ± 6.853 | -5.429 / +0.494 / +6.029 | 22/25 |
| no_high_density | f_only lgbm_joint_B | +0.581 ± 0.985 | -0.178 / +0.442 / +1.790 | 7/25 |
| no_high_density | f_only part_joint_B | +0.340 ± 0.925 | -0.256 / +0.199 / +1.422 | 11/25 |

## Toy coverage

| Density rule | Tagger | Interval | 68% covered | 95% covered | Mean half-width 68% / 95% [pp] |
|---|---|---|---:|---:|---|
| legacy | lgbm_joint_B | A | 189/240 | 239/240 | 7.104 / 15.014 |
| legacy | lgbm_joint_B | B | 174/240 | 232/240 | 2.935 / 6.217 |
| legacy | lgbm_joint_B | none | 44/240 | 50/240 | 0.274 / 0.537 |
| legacy | lgbm_joint_B | none_same_width_as_A | 230/240 | 240/240 | 7.104 / 15.014 |
| legacy | part_joint_B | A | 194/240 | 240/240 | 6.409 / 13.523 |
| legacy | part_joint_B | B | 178/240 | 231/240 | 2.973 / 6.305 |
| legacy | part_joint_B | none | 43/240 | 52/240 | 0.232 / 0.455 |
| legacy | part_joint_B | none_same_width_as_A | 230/240 | 240/240 | 6.409 / 13.523 |
| flat_nearest | lgbm_joint_B | A | 190/240 | 239/240 | 7.101 / 15.007 |
| flat_nearest | lgbm_joint_B | B | 174/240 | 232/240 | 2.921 / 6.185 |
| flat_nearest | lgbm_joint_B | none | 44/240 | 50/240 | 0.274 / 0.537 |
| flat_nearest | lgbm_joint_B | none_same_width_as_A | 230/240 | 240/240 | 7.101 / 15.007 |
| flat_nearest | part_joint_B | A | 194/240 | 240/240 | 6.406 / 13.517 |
| flat_nearest | part_joint_B | B | 179/240 | 232/240 | 2.961 / 6.280 |
| flat_nearest | part_joint_B | none | 43/240 | 52/240 | 0.232 / 0.455 |
| flat_nearest | part_joint_B | none_same_width_as_A | 230/240 | 240/240 | 6.406 / 13.517 |
| missing_to_unity | lgbm_joint_B | A | 190/240 | 239/240 | 7.102 / 15.008 |
| missing_to_unity | lgbm_joint_B | B | 174/240 | 232/240 | 2.921 / 6.185 |
| missing_to_unity | lgbm_joint_B | none | 44/240 | 50/240 | 0.274 / 0.537 |
| missing_to_unity | lgbm_joint_B | none_same_width_as_A | 230/240 | 240/240 | 7.102 / 15.008 |
| missing_to_unity | part_joint_B | A | 195/240 | 240/240 | 6.406 / 13.517 |
| missing_to_unity | part_joint_B | B | 179/240 | 232/240 | 2.961 / 6.279 |
| missing_to_unity | part_joint_B | none | 43/240 | 52/240 | 0.232 / 0.455 |
| missing_to_unity | part_joint_B | none_same_width_as_A | 230/240 | 240/240 | 6.406 / 13.517 |

Recomputed 102 inner replicas. The maximum BDT full-versus-subset score change difference was 2.64e-16.

Within each toy-family cell, the order is legacy / flat nearest / missing to unity.

| Tagger and interval | Family | Bias [pp] | RMS [pp] | 68% half-width [pp] | 95% half-width [pp] | 68% covered | 95% covered |
|---|---|---:|---:|---:|---:|---:|---:|
| lgbm_joint_B A | F1_step | -4.686 / -4.686 / -4.686 | 6.263 / 6.263 / 6.263 | 7.185 / 7.183 / 7.184 | 15.195 / 15.192 / 15.192 | 31 / 31 / 31 of 40 | 39 / 39 / 39 of 40 |
| lgbm_joint_B A | F2_layers | -3.830 / -3.830 / -3.830 | 5.236 / 5.236 / 5.236 | 7.053 / 7.037 / 7.035 | 14.891 / 14.856 / 14.852 | 32 / 32 / 32 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B A | F3_pt | -1.869 / -1.869 / -1.869 | 5.249 / 5.249 / 5.249 | 7.226 / 7.214 / 7.212 | 15.298 / 15.271 / 15.265 | 32 / 32 / 32 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B A | F4_blocks | -3.005 / -3.005 / -3.005 | 4.892 / 4.892 / 4.892 | 7.022 / 7.030 / 7.031 | 14.834 / 14.852 / 14.854 | 33 / 34 / 34 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B A | F5_corr_extra | -4.315 / -4.315 / -4.315 | 5.401 / 5.401 / 5.401 | 7.041 / 7.043 / 7.045 | 14.864 / 14.870 / 14.874 | 32 / 32 / 32 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B A | F6_inner_flat | -4.900 / -4.900 / -4.900 | 5.859 / 5.859 / 5.859 | 7.099 / 7.101 / 7.102 | 15.001 / 15.005 / 15.008 | 29 / 29 / 29 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B B | F1_step | -1.980 / -1.980 / -1.980 | 3.128 / 3.128 / 3.128 | 2.874 / 2.873 / 2.873 | 6.079 / 6.075 / 6.077 | 26 / 26 / 26 of 40 | 39 / 39 / 39 of 40 |
| lgbm_joint_B B | F2_layers | -1.233 / -1.233 / -1.233 | 2.034 / 2.034 / 2.034 | 3.009 / 2.949 / 2.946 | 6.382 / 6.246 / 6.241 | 36 / 36 / 36 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B B | F3_pt | 0.884 / 0.884 / 0.884 | 4.278 / 4.278 / 4.278 | 3.030 / 2.993 / 2.991 | 6.435 / 6.352 / 6.345 | 16 / 16 / 16 of 40 | 35 / 35 / 35 of 40 |
| lgbm_joint_B B | F4_blocks | -1.004 / -1.004 / -1.004 | 2.012 / 2.012 / 2.012 | 2.863 / 2.873 / 2.875 | 6.055 / 6.078 / 6.081 | 33 / 33 / 33 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B B | F5_corr_extra | -0.998 / -0.998 / -0.998 | 1.760 / 1.760 / 1.760 | 2.877 / 2.878 / 2.880 | 6.084 / 6.086 / 6.090 | 35 / 35 / 35 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B B | F6_inner_flat | -1.511 / -1.511 / -1.511 | 2.600 / 2.600 / 2.600 | 2.957 / 2.960 / 2.962 | 6.268 / 6.274 / 6.278 | 28 / 28 / 28 of 40 | 38 / 38 / 38 of 40 |
| lgbm_joint_B none | F1_step | 0.161 / 0.161 / 0.161 | 3.701 / 3.701 / 3.701 | 0.274 / 0.274 / 0.274 | 0.537 / 0.537 / 0.537 | 0 / 0 / 0 of 40 | 0 / 0 / 0 of 40 |
| lgbm_joint_B none | F2_layers | 0.467 / 0.467 / 0.467 | 1.141 / 1.141 / 1.141 | 0.274 / 0.274 / 0.274 | 0.537 / 0.537 / 0.537 | 5 / 5 / 5 of 40 | 9 / 9 / 9 of 40 |
| lgbm_joint_B none | F3_pt | 2.793 / 2.793 / 2.793 | 5.295 / 5.295 / 5.295 | 0.274 / 0.274 / 0.274 | 0.537 / 0.537 / 0.537 | 0 / 0 / 0 of 40 | 1 / 1 / 1 of 40 |
| lgbm_joint_B none | F4_blocks | 0.097 / 0.097 / 0.097 | 0.118 / 0.118 / 0.118 | 0.274 / 0.274 / 0.274 | 0.537 / 0.537 / 0.537 | 39 / 39 / 39 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B none | F5_corr_extra | 2.132 / 2.132 / 2.132 | 2.203 / 2.203 / 2.203 | 0.274 / 0.274 / 0.274 | 0.537 / 0.537 / 0.537 | 0 / 0 / 0 of 40 | 0 / 0 / 0 of 40 |
| lgbm_joint_B none | F6_inner_flat | 0.568 / 0.568 / 0.568 | 2.861 / 2.861 / 2.861 | 0.274 / 0.274 / 0.274 | 0.537 / 0.537 / 0.537 | 0 / 0 / 0 of 40 | 0 / 0 / 0 of 40 |
| lgbm_joint_B none_same_width_as_A | F1_step | 0.161 / 0.161 / 0.161 | 3.701 / 3.701 / 3.701 | 7.185 / 7.183 / 7.184 | 15.195 / 15.192 / 15.192 | 37 / 37 / 37 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B none_same_width_as_A | F2_layers | 0.467 / 0.467 / 0.467 | 1.141 / 1.141 / 1.141 | 7.053 / 7.037 / 7.035 | 14.891 / 14.856 / 14.852 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B none_same_width_as_A | F3_pt | 2.793 / 2.793 / 2.793 | 5.295 / 5.295 / 5.295 | 7.226 / 7.214 / 7.212 | 15.298 / 15.271 / 15.265 | 33 / 33 / 33 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B none_same_width_as_A | F4_blocks | 0.097 / 0.097 / 0.097 | 0.118 / 0.118 / 0.118 | 7.022 / 7.030 / 7.031 | 14.834 / 14.852 / 14.854 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B none_same_width_as_A | F5_corr_extra | 2.132 / 2.132 / 2.132 | 2.203 / 2.203 / 2.203 | 7.041 / 7.043 / 7.045 | 14.864 / 14.870 / 14.874 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |
| lgbm_joint_B none_same_width_as_A | F6_inner_flat | 0.568 / 0.568 / 0.568 | 2.861 / 2.861 / 2.861 | 7.099 / 7.101 / 7.102 | 15.001 / 15.005 / 15.008 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B A | F1_step | -3.938 / -3.938 / -3.938 | 5.518 / 5.518 / 5.518 | 6.463 / 6.461 / 6.461 | 13.645 / 13.640 / 13.641 | 31 / 31 / 31 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B A | F2_layers | -3.171 / -3.171 / -3.171 | 4.417 / 4.417 / 4.417 | 6.361 / 6.345 / 6.343 | 13.407 / 13.372 / 13.367 | 33 / 33 / 33 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B A | F3_pt | -1.444 / -1.444 / -1.444 | 4.678 / 4.678 / 4.678 | 6.523 / 6.514 / 6.512 | 13.790 / 13.768 / 13.764 | 33 / 33 / 33 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B A | F4_blocks | -2.388 / -2.388 / -2.388 | 4.125 / 4.125 / 4.125 | 6.282 / 6.289 / 6.290 | 13.240 / 13.256 / 13.259 | 35 / 35 / 35 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B A | F5_corr_extra | -4.222 / -4.222 / -4.222 | 5.132 / 5.132 / 5.132 | 6.379 / 6.380 / 6.382 | 13.448 / 13.452 / 13.455 | 30 / 30 / 31 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B A | F6_inner_flat | -4.029 / -4.029 / -4.029 | 4.916 / 4.916 / 4.916 | 6.447 / 6.449 / 6.451 | 13.608 / 13.612 / 13.616 | 32 / 32 / 32 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B B | F1_step | -1.881 / -1.881 / -1.881 | 3.150 / 3.150 / 3.150 | 2.924 / 2.923 / 2.923 | 6.196 / 6.192 / 6.193 | 27 / 27 / 27 of 40 | 38 / 39 / 39 of 40 |
| part_joint_B B | F2_layers | -1.241 / -1.241 / -1.241 | 2.006 / 2.006 / 2.006 | 3.027 / 2.974 / 2.971 | 6.427 / 6.307 / 6.301 | 36 / 36 / 36 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B B | F3_pt | 0.647 / 0.647 / 0.647 | 3.927 / 3.927 / 3.927 | 3.070 / 3.042 / 3.040 | 6.528 / 6.466 / 6.460 | 22 / 22 / 22 of 40 | 35 / 35 / 35 of 40 |
| part_joint_B B | F4_blocks | -0.881 / -0.881 / -0.881 | 1.979 / 1.979 / 1.979 | 2.882 / 2.892 / 2.893 | 6.101 / 6.124 / 6.126 | 34 / 34 / 34 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B B | F5_corr_extra | -1.705 / -1.705 / -1.705 | 2.248 / 2.248 / 2.248 | 2.935 / 2.935 / 2.936 | 6.218 / 6.219 / 6.221 | 30 / 30 / 30 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B B | F6_inner_flat | -1.413 / -1.413 / -1.413 | 2.541 / 2.541 / 2.541 | 2.998 / 3.002 / 3.004 | 6.363 / 6.372 / 6.376 | 29 / 30 / 30 of 40 | 38 / 38 / 38 of 40 |
| part_joint_B none | F1_step | 0.138 / 0.138 / 0.138 | 3.800 / 3.800 / 3.800 | 0.232 / 0.232 / 0.232 | 0.455 / 0.455 / 0.455 | 0 / 0 / 0 of 40 | 0 / 0 / 0 of 40 |
| part_joint_B none | F2_layers | 0.332 / 0.332 / 0.332 | 0.981 / 0.981 / 0.981 | 0.232 / 0.232 / 0.232 | 0.455 / 0.455 / 0.455 | 6 / 6 / 6 of 40 | 10 / 10 / 10 of 40 |
| part_joint_B none | F3_pt | 2.424 / 2.424 / 2.424 | 4.803 / 4.803 / 4.803 | 0.232 / 0.232 / 0.232 | 0.455 / 0.455 / 0.455 | 0 / 0 / 0 of 40 | 0 / 0 / 0 of 40 |
| part_joint_B none | F4_blocks | 0.089 / 0.089 / 0.089 | 0.113 / 0.113 / 0.113 | 0.232 / 0.232 / 0.232 | 0.455 / 0.455 / 0.455 | 37 / 37 / 37 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B none | F5_corr_extra | 1.346 / 1.346 / 1.346 | 1.466 / 1.466 / 1.466 | 0.232 / 0.232 / 0.232 | 0.455 / 0.455 / 0.455 | 0 / 0 / 0 of 40 | 2 / 2 / 2 of 40 |
| part_joint_B none | F6_inner_flat | 0.539 / 0.539 / 0.539 | 2.870 / 2.870 / 2.870 | 0.232 / 0.232 / 0.232 | 0.455 / 0.455 / 0.455 | 0 / 0 / 0 of 40 | 0 / 0 / 0 of 40 |
| part_joint_B none_same_width_as_A | F1_step | 0.138 / 0.138 / 0.138 | 3.800 / 3.800 / 3.800 | 6.463 / 6.461 / 6.461 | 13.645 / 13.640 / 13.641 | 36 / 36 / 36 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B none_same_width_as_A | F2_layers | 0.332 / 0.332 / 0.332 | 0.981 / 0.981 / 0.981 | 6.361 / 6.345 / 6.343 | 13.407 / 13.372 / 13.367 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B none_same_width_as_A | F3_pt | 2.424 / 2.424 / 2.424 | 4.803 / 4.803 / 4.803 | 6.523 / 6.514 / 6.512 | 13.790 / 13.768 / 13.764 | 34 / 34 / 34 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B none_same_width_as_A | F4_blocks | 0.089 / 0.089 / 0.089 | 0.113 / 0.113 / 0.113 | 6.282 / 6.289 / 6.290 | 13.240 / 13.256 / 13.259 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B none_same_width_as_A | F5_corr_extra | 1.346 / 1.346 / 1.346 | 1.466 / 1.466 / 1.466 | 6.379 / 6.380 / 6.382 | 13.448 / 13.452 / 13.455 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |
| part_joint_B none_same_width_as_A | F6_inner_flat | 0.539 / 0.539 / 0.539 | 2.870 / 2.870 / 2.870 | 6.447 / 6.449 / 6.451 | 13.608 / 13.612 / 13.616 | 40 / 40 / 40 of 40 | 40 / 40 / 40 of 40 |

## Clipped pair refit

At rho=0 the spatial SD is 0.012400555, chi-squared is 76.907848169, and the maximum parameter difference is 0.
Reference normalizations and the run-weighted spatial map are held fixed at the independent-leg baseline. The fitted ratio uses clipped leg survivals at a=0.85 and propagation uses the physical rho.

| Mode and tagger | Frozen envelope [pp] | R2 [pp] | R3 [pp] |
|---|---:|---:|---:|
| A lgbm_joint_B | 0.6543 | 0.7298 | 0.7401 |
| A part_joint_B | 0.6865 | 0.7833 | 0.7851 |
| B lgbm_joint_B | 0.9134 | 0.9968 | 0.9992 |
| B part_joint_B | 0.6470 | 0.7543 | 0.7487 |

## Independent high-pT slope

Conditional main gamma = 0.37937, chi-squared minimum = 70.76574, delta chi-squared at zero = 6.14211.
The conditional profile intervals at delta chi-squared 1 and 4 are 0.22213 to 0.54307 and 0.07063 to 0.71399.
The fixed-beta reference chi-squared changes from 61.660 to 67.900. The reference-only fit gives beta = 0.0792, gamma = 0.1683, delta chi-squared at zero = 0.953.
The joint minimum gives beta = 0.1281, gamma = 0.3570, and joint delta chi-squared at zero = 7.975. Paired bootstrap gamma SD = 0.1445, correlation = 0.658, gamma positive = 98.0%.
Combined reference and main cell residuals with shared mother-bin normalizations profiled at each slope. The paired Poisson bootstrap captures shared event fluctuations. Spatial map fixed at the nominal fit. Groups lacking reference support in a replica use its saved integrated normalization. The objective uses diagonal cell errors and is a composite diagnostic.

| Gamma point | Scope | BDT / ParT relative shift [%] | Clipped / tracks |
|---|---|---:|---:|
| 0.0 | R5_only_replace | +0.175 / -0.207 | 0/7906 |
| 0.0 | all_r44_255_replace | +0.175 / -0.207 | 0/21190 |
| 0.0706 | R5_only_replace | +0.390 / -0.022 | 21/7906 |
| 0.0706 | all_r44_255_replace | +1.693 / +1.373 | 307/21190 |
| 0.3794 | R5_only_replace | +0.808 / +0.349 | 1101/7906 |
| 0.3794 | all_r44_255_replace | +4.754 / +4.104 | 6208/21190 |
| 0.714 | R5_only_replace | +0.871 / +0.490 | 1658/7906 |
| 0.714 | all_r44_255_replace | +5.179 / +4.554 | 7922/21190 |
| joint | R5_only_replace | +0.771 / +0.504 | 1424/7906 |
| joint | all_r44_255_replace | +5.175 / +4.617 | 7247/21190 |

## Seed averaging

| Mass and tagger | Fractional pass jets | Opposite flips | Abs then mean R5 [%] | Mean then abs R5 [%] |
|---|---:|---:|---:|---:|
| 40 lgbm | 1161 | 419 | 6.243 | 6.210 |
| 40 part | 2326 | 367 | 6.949 | 6.918 |
| 15 lgbm | 339 | 124 | 17.812 | 17.848 |
| 15 part | 677 | 136 | 15.295 | 15.325 |
