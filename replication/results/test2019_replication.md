# Test 2019 RMSE, paper-setting retrains (batch 32, lr 2e-4, 100 ep, best-val ckpt; 20-step rollout, lat-weighted)

Authors = UNet boundary forcing, read off Fig. 1 of arXiv 2509.00653 (approximate). HGT500 in m.

## TMP

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| paper UNet (approx) | 1.12 | 1.43 | 1.6 | 1.72 | 1.85 | 1.95 |
| paper Graphcast (approx) | 0.95 | 1.18 | - | 1.47 | - | 1.7 |
| paper Stormer (approx) | 1.03 | 1.28 | - | 1.57 | - | 1.78 |
| unet_baseline_bs32_full_epoch_099 | 1.13 | 1.44 | 1.76 | 2.00 | 2.19 | 2.36 |
| gt_baseline_bs32_full_epoch_088 | 0.94 | 1.23 | 1.45 | 1.58 | 1.65 | 1.71 |
| unet_crps_v2_bs32_full_epoch_019 | 1.11 | 1.40 | 1.69 | 1.91 | 2.08 | 2.24 |
| gt_crps_bs32_full_epoch_019 | 1.17 | 1.46 | 1.70 | 1.86 | 1.96 | 2.04 |
| gt_baseline_bs32_ft2_epoch_004 | 0.94 | 1.21 | 1.44 | 1.56 | 1.64 | 1.69 |
| unet_crps_v2_bs32_ft2_epoch_003 | 1.11 | 1.37 | 1.63 | 1.82 | 1.97 | 2.10 |
| gt_baseline_bs32_qk_epoch_060 | 0.94 | 1.24 | 1.46 | 1.58 | 1.65 | 1.69 |
| gt_baseline_bs32_qk_ft2_epoch_002 | 0.94 | 1.23 | 1.45 | 1.56 | 1.63 | 1.67 |
| gt_baseline_bs32_qk_ft4_epoch_002 | 0.94 | 1.21 | 1.42 | 1.53 | 1.60 | 1.64 |
| gt_crps_bs32_qk_epoch_011 | 0.96 | 1.24 | 1.43 | 1.54 | 1.60 | 1.65 |
| gt_era5land_bs32_full_epoch_058 | 0.92 | 1.25 | 1.50 | 1.62 | 1.70 | 1.75 |

## PRMSL

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| paper UNet (approx) | 63 | 90 | 105 | 115 | 128 | 135 |
| paper Graphcast (approx) | 57 | 80 | - | 108 | - | 125 |
| paper Stormer (approx) | 58 | 76 | - | 104 | - | 124 |
| unet_baseline_bs32_full_epoch_099 | 63.79 | 96.54 | 121.60 | 136.69 | 148.78 | 160.03 |
| gt_baseline_bs32_full_epoch_088 | 56.88 | 84.85 | 102.78 | 112.78 | 119.88 | 124.34 |
| unet_crps_v2_bs32_full_epoch_019 | 62.24 | 90.61 | 112.74 | 125.79 | 136.87 | 148.13 |
| gt_crps_bs32_full_epoch_019 | 69.03 | 109.70 | 137.51 | 151.15 | 161.07 | 166.01 |
| gt_baseline_bs32_ft2_epoch_004 | 56.72 | 82.29 | 98.37 | 107.41 | 113.72 | 118.29 |
| unet_crps_v2_bs32_ft2_epoch_003 | 62.43 | 87.28 | 106.43 | 117.85 | 127.46 | 136.47 |
| gt_baseline_bs32_qk_epoch_060 | 57.14 | 85.88 | 102.93 | 110.65 | 115.17 | 118.83 |
| gt_baseline_bs32_qk_ft2_epoch_002 | 57.23 | 84.01 | 99.05 | 105.71 | 109.71 | 112.98 |
| gt_baseline_bs32_qk_ft4_epoch_002 | 57.48 | 83.68 | 98.19 | 104.45 | 108.07 | 110.83 |
| gt_crps_bs32_qk_epoch_011 | 57.68 | 85.89 | 101.61 | 108.73 | 112.87 | 116.31 |
| gt_era5land_bs32_full_epoch_058 | 57.54 | 87.49 | 106.02 | 116.23 | 122.91 | 128.19 |

## HGT500_m

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| paper UNet (approx) | 4.6 | 7.6 | 10.0 | 11.7 | 13.3 | 14.3 |
| paper Graphcast (approx) | 4.28 | 6.73 | - | 10.7 | - | 12.0 |
| paper Stormer (approx) | 4.08 | 6.12 | - | 8.97 | - | 10.19 |
| unet_baseline_bs32_full_epoch_099 | 4.43 | 8.43 | 12.40 | 14.46 | 15.97 | 17.38 |
| gt_baseline_bs32_full_epoch_088 | 4.16 | 7.04 | 9.70 | 11.22 | 12.45 | 13.57 |
| unet_crps_v2_bs32_full_epoch_019 | 4.35 | 8.16 | 11.73 | 13.47 | 14.63 | 15.66 |
| gt_crps_bs32_full_epoch_019 | 4.59 | 8.99 | 13.08 | 15.38 | 16.85 | 18.05 |
| gt_baseline_bs32_ft2_epoch_004 | 4.09 | 6.63 | 9.00 | 10.42 | 11.59 | 12.64 |
| unet_crps_v2_bs32_ft2_epoch_003 | 4.36 | 7.47 | 10.41 | 11.83 | 12.68 | 13.33 |
| gt_baseline_bs32_qk_epoch_060 | 4.11 | 7.05 | 9.65 | 10.86 | 11.58 | 12.20 |
| gt_baseline_bs32_qk_ft2_epoch_002 | 4.07 | 6.85 | 9.28 | 10.39 | 11.06 | 11.64 |
| gt_baseline_bs32_qk_ft4_epoch_002 | 4.07 | 6.74 | 8.99 | 9.96 | 10.50 | 10.93 |
| gt_crps_bs32_qk_epoch_011 | 4.02 | 6.99 | 9.62 | 10.85 | 11.50 | 12.19 |
| gt_era5land_bs32_full_epoch_058 | 4.14 | 7.54 | 10.45 | 11.91 | 12.84 | 13.56 |

## UGRD

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| paper UNet (approx) | 0.83 | 1.12 | 1.25 | 1.32 | 1.38 | 1.5 |
| paper Graphcast (approx) | 0.8 | 1.08 | - | 1.27 | - | 1.4 |
| paper Stormer (approx) | 0.81 | 1.06 | - | 1.25 | - | 1.37 |
| unet_baseline_bs32_full_epoch_099 | 0.84 | 1.19 | 1.40 | 1.53 | 1.63 | 1.71 |
| gt_baseline_bs32_full_epoch_088 | 0.83 | 1.12 | 1.28 | 1.37 | 1.43 | 1.47 |
| unet_crps_v2_bs32_full_epoch_019 | 0.84 | 1.16 | 1.33 | 1.45 | 1.53 | 1.60 |
| gt_crps_bs32_full_epoch_019 | 1.02 | 1.29 | 1.45 | 1.54 | 1.60 | 1.63 |
| gt_baseline_bs32_ft2_epoch_004 | 0.83 | 1.10 | 1.24 | 1.33 | 1.38 | 1.42 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.85 | 1.14 | 1.29 | 1.38 | 1.45 | 1.50 |
| gt_baseline_bs32_qk_epoch_060 | 0.80 | 1.11 | 1.28 | 1.37 | 1.42 | 1.45 |
| gt_baseline_bs32_qk_ft2_epoch_002 | 0.80 | 1.10 | 1.26 | 1.34 | 1.38 | 1.41 |
| gt_baseline_bs32_qk_ft4_epoch_002 | 0.81 | 1.10 | 1.25 | 1.32 | 1.36 | 1.39 |
| gt_crps_bs32_qk_epoch_011 | 0.83 | 1.12 | 1.27 | 1.34 | 1.38 | 1.40 |
| gt_era5land_bs32_full_epoch_058 | 0.81 | 1.12 | 1.29 | 1.40 | 1.46 | 1.50 |

# Test 2019 CRPS (ensemble runs)

Lat-weighted CRPS of the test ensemble (members = MEMBERS in test_replication.sbatch, default 16); same units as RMSE.

## crps_TMP

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.498 | 0.621 | 0.752 | 0.848 | 0.931 | 1.01 |
| gt_crps_bs32_full_epoch_019 | 0.472 | 0.569 | 0.669 | 0.726 | 0.767 | 0.792 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.501 | 0.609 | 0.726 | 0.808 | 0.88 | 0.943 |
| gt_crps_bs32_qk_epoch_011 | 0.416 | 0.54 | 0.631 | 0.683 | 0.709 | 0.732 |

## crps_PRMSL

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 31.9 | 44.3 | 55 | 61.5 | 67.5 | 73.8 |
| gt_crps_bs32_full_epoch_019 | 30.6 | 48.8 | 62.6 | 68.6 | 73.3 | 75.1 |
| unet_crps_v2_bs32_ft2_epoch_003 | 32.2 | 43.2 | 52.5 | 58.3 | 63.5 | 68.3 |
| gt_crps_bs32_qk_epoch_011 | 31 | 44.5 | 51.8 | 54.8 | 56.3 | 57.8 |

## crps_HGT500

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 2.39 | 4.33 | 6.23 | 7.1 | 7.67 | 8.26 |
| gt_crps_bs32_full_epoch_019 | 2.19 | 4.16 | 6.29 | 7.53 | 8.41 | 9.1 |
| unet_crps_v2_bs32_ft2_epoch_003 | 2.43 | 4.02 | 5.59 | 6.29 | 6.68 | 7.04 |
| gt_crps_bs32_qk_epoch_011 | 2.2 | 3.7 | 5.17 | 5.86 | 6.21 | 6.62 |

## crps_UGRD

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.419 | 0.561 | 0.642 | 0.697 | 0.737 | 0.77 |
| gt_crps_bs32_full_epoch_019 | 0.457 | 0.571 | 0.645 | 0.686 | 0.709 | 0.725 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.422 | 0.553 | 0.622 | 0.668 | 0.7 | 0.725 |
| gt_crps_bs32_qk_epoch_011 | 0.401 | 0.544 | 0.61 | 0.644 | 0.659 | 0.668 |

# Test 2019 spread/skill ratio

Ensemble spread / RMSE of the ensemble mean; 1 = calibrated, <1 under-dispersive.

## ssr_TMP

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.785 | 0.938 | 0.937 | 0.935 | 0.922 | 0.913 |
| gt_crps_bs32_full_epoch_019 | 0.808 | 0.955 | 0.948 | 0.972 | 0.974 | 0.988 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.751 | 0.893 | 0.894 | 0.894 | 0.881 | 0.872 |
| gt_crps_bs32_qk_epoch_011 | 0.771 | 0.777 | 0.737 | 0.723 | 0.733 | 0.735 |

## ssr_PRMSL

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.629 | 0.864 | 0.883 | 0.904 | 0.906 | 0.894 |
| gt_crps_bs32_full_epoch_019 | 0.889 | 0.942 | 0.914 | 0.928 | 0.92 | 0.932 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.615 | 0.777 | 0.809 | 0.831 | 0.839 | 0.831 |
| gt_crps_bs32_qk_epoch_011 | 0.493 | 0.615 | 0.641 | 0.66 | 0.673 | 0.675 |

## ssr_HGT500

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.686 | 0.958 | 0.955 | 1.01 | 1.05 | 1.05 |
| gt_crps_bs32_full_epoch_019 | 0.914 | 1.01 | 0.951 | 0.922 | 0.879 | 0.861 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.629 | 0.789 | 0.788 | 0.826 | 0.852 | 0.867 |
| gt_crps_bs32_qk_epoch_011 | 0.697 | 0.827 | 0.783 | 0.781 | 0.794 | 0.789 |

## ssr_UGRD

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.717 | 0.813 | 0.832 | 0.838 | 0.843 | 0.843 |
| gt_crps_bs32_full_epoch_019 | 0.812 | 0.84 | 0.829 | 0.83 | 0.833 | 0.838 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.693 | 0.774 | 0.79 | 0.796 | 0.8 | 0.804 |
| gt_crps_bs32_qk_epoch_011 | 0.718 | 0.678 | 0.68 | 0.684 | 0.701 | 0.707 |

# Test 2019 heat extremes (TMP)

Threshold-weighted CRPS above the per-pixel train q95 of TMP, and Brier scores for TMP > 40 C / > 45 C.

## twcrps_TMP

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.0285 | 0.0332 | 0.0409 | 0.0463 | 0.0513 | 0.0549 |
| gt_crps_bs32_full_epoch_019 | 0.0254 | 0.0307 | 0.0365 | 0.0396 | 0.0412 | 0.0424 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.0288 | 0.0325 | 0.0396 | 0.0448 | 0.0498 | 0.0536 |
| gt_crps_bs32_qk_epoch_011 | 0.0244 | 0.0295 | 0.0338 | 0.0362 | 0.0376 | 0.0384 |

## brier_TMP_gt40

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.00241 | 0.0031 | 0.00382 | 0.00428 | 0.00471 | 0.00497 |
| gt_crps_bs32_full_epoch_019 | 0.00262 | 0.0035 | 0.00417 | 0.00462 | 0.00501 | 0.00531 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.00244 | 0.003 | 0.00365 | 0.00405 | 0.00442 | 0.00462 |
| gt_crps_bs32_qk_epoch_011 | 0.00215 | 0.00286 | 0.00335 | 0.0037 | 0.00396 | 0.00419 |

## brier_TMP_gt45

| model | 006h | 024h | 048h | 072h | 096h | 120h |
|---|---|---|---|---|---|---|
| unet_crps_v2_bs32_full_epoch_019 | 0.000228 | 0.000256 | 0.000307 | 0.000344 | 0.000364 | 0.000371 |
| gt_crps_bs32_full_epoch_019 | 0.000231 | 0.000321 | 0.000407 | 0.000433 | 0.000459 | 0.000477 |
| unet_crps_v2_bs32_ft2_epoch_003 | 0.000228 | 0.000256 | 0.000304 | 0.000336 | 0.00036 | 0.000376 |
| gt_crps_bs32_qk_epoch_011 | 0.000214 | 0.000268 | 0.000307 | 0.000338 | 0.000357 | 0.000361 |
