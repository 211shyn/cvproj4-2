# gatedpr: gated_memsel_pr_full

Videos finished by every model only.

## J&F (mean over objects, %)

| model_name | dataset_name | J | F | JF | n_objects | n_videos |
|---|---|---|---|---|---|---|
| sam2 | davis2017 | 86.73 | 92.72 | 89.72 | 61 | 30 |
| samurai_objthr0 | davis2017 | 85.91 | 91.98 | 88.94 | 61 | 30 |
| oracle_sam2_t05_nobf | davis2017 | 86.36 | 92.20 | 89.28 | 61 | 30 |
| oracle_sam2_t05_nobf_pr | davis2017 | 86.66 | 92.59 | 89.62 | 61 | 30 |
| gate_sam2_obj2_pr | davis2017 | 86.71 | 92.70 | 89.70 | 61 | 30 |
| gate_sam2_obj4_pr | davis2017 | 85.64 | 91.61 | 88.62 | 61 | 30 |
| gate_sam2_obj4_bf_pr | davis2017 | 85.57 | 91.53 | 88.55 | 61 | 30 |
| gate_sam2_anchor04_pr | davis2017 | 86.49 | 92.40 | 89.44 | 61 | 30 |
| gate_samurai_obj4_pr | davis2017 | 85.57 | 91.40 | 88.49 | 61 | 30 |
| gate_samurai_obj4_bf_pr | davis2017 | 85.77 | 91.78 | 88.77 | 61 | 30 |
| sam2 | mose | 74.20 | 81.51 | 77.85 | 368 | 150 |
| samurai_objthr0 | mose | 74.16 | 81.37 | 77.76 | 368 | 150 |
| oracle_sam2_t05_nobf | mose | 76.19 | 82.95 | 79.57 | 368 | 150 |
| oracle_sam2_t05_nobf_pr | mose | 74.85 | 82.16 | 78.50 | 368 | 150 |
| gate_sam2_obj2_pr | mose | 74.23 | 81.32 | 77.78 | 368 | 150 |
| gate_sam2_obj4_pr | mose | 74.32 | 81.41 | 77.86 | 368 | 150 |
| gate_sam2_obj4_bf_pr | mose | 74.53 | 81.74 | 78.14 | 368 | 150 |
| gate_sam2_anchor04_pr | mose | 73.90 | 81.16 | 77.53 | 368 | 150 |
| gate_samurai_obj4_pr | mose | 73.09 | 80.35 | 76.72 | 368 | 150 |
| gate_samurai_obj4_bf_pr | mose | 74.40 | 81.68 | 78.04 | 368 | 150 |

## Video-level paired J&F difference (model - baseline, J&F points)

| dataset_name | baseline | model_name | n_pairs | mean_diff | ci95_lo | ci95_hi | n_b_better | n_a_better | n_tie | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|
| davis2017 | sam2 | samurai_objthr0 | 30 | -0.286 | -1.318 | 0.509 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | oracle_sam2_t05_nobf | 30 | -0.187 | -0.662 | 0.159 | 3 | 5 | 22 | 0.484 |
| davis2017 | sam2 | oracle_sam2_t05_nobf_pr | 30 | -0.070 | -0.180 | 0.003 | 3 | 5 | 22 | 0.263 |
| davis2017 | sam2 | gate_sam2_obj2_pr | 30 | -0.009 | -0.025 | 0.000 | 0 | 2 | 28 | 0.180 |
| davis2017 | sam2 | gate_sam2_obj4_pr | 30 | -0.452 | -1.343 | 0.000 | 1 | 3 | 26 | 0.144 |
| davis2017 | sam2 | gate_sam2_obj4_bf_pr | 30 | -0.479 | -1.434 | 0.000 | 1 | 3 | 26 | 0.144 |
| davis2017 | sam2 | gate_sam2_anchor04_pr | 30 | -0.155 | -0.409 | 0.001 | 2 | 4 | 24 | 0.249 |
| davis2017 | sam2 | gate_samurai_obj4_pr | 30 | -0.568 | -1.535 | -0.037 | 8 | 22 | 0 | 0.014 |
| davis2017 | sam2 | gate_samurai_obj4_bf_pr | 30 | -0.359 | -1.503 | 0.467 | 8 | 22 | 0 | 0.038 |
| davis2017 | samurai_objthr0 | sam2 | 30 | 0.286 | -0.509 | 1.318 | 22 | 8 | 0 | 0.036 |
| davis2017 | samurai_objthr0 | oracle_sam2_t05_nobf | 30 | 0.098 | -0.355 | 0.658 | 21 | 9 | 0 | 0.152 |
| davis2017 | samurai_objthr0 | oracle_sam2_t05_nobf_pr | 30 | 0.216 | -0.546 | 1.225 | 20 | 10 | 0 | 0.280 |
| davis2017 | samurai_objthr0 | gate_sam2_obj2_pr | 30 | 0.277 | -0.511 | 1.291 | 22 | 8 | 0 | 0.038 |
| davis2017 | samurai_objthr0 | gate_sam2_obj4_pr | 30 | -0.167 | -0.616 | 0.112 | 21 | 9 | 0 | 0.164 |
| davis2017 | samurai_objthr0 | gate_sam2_obj4_bf_pr | 30 | -0.194 | -0.667 | 0.110 | 21 | 9 | 0 | 0.158 |
| davis2017 | samurai_objthr0 | gate_sam2_anchor04_pr | 30 | 0.130 | -0.627 | 1.059 | 22 | 8 | 0 | 0.043 |
| davis2017 | samurai_objthr0 | gate_samurai_obj4_pr | 30 | -0.282 | -0.727 | -0.007 | 0 | 6 | 24 | 0.028 |
| davis2017 | samurai_objthr0 | gate_samurai_obj4_bf_pr | 30 | -0.073 | -0.211 | 0.006 | 1 | 3 | 26 | 0.273 |
| mose | sam2 | samurai_objthr0 | 150 | -0.473 | -1.514 | 0.436 | 66 | 74 | 10 | 0.904 |
| mose | sam2 | oracle_sam2_t05_nobf | 150 | 1.365 | -0.273 | 3.129 | 65 | 28 | 57 | 0.001 |
| mose | sam2 | oracle_sam2_t05_nobf_pr | 150 | 0.561 | -0.086 | 1.219 | 53 | 34 | 63 | 0.009 |
| mose | sam2 | gate_sam2_obj2_pr | 150 | 0.182 | -0.199 | 0.645 | 29 | 31 | 90 | 0.848 |
| mose | sam2 | gate_sam2_obj4_pr | 150 | 0.117 | -0.423 | 0.730 | 36 | 51 | 63 | 0.381 |
| mose | sam2 | gate_sam2_obj4_bf_pr | 150 | 0.530 | -0.060 | 1.321 | 44 | 43 | 63 | 0.534 |
| mose | sam2 | gate_sam2_anchor04_pr | 150 | -0.436 | -1.063 | 0.066 | 31 | 44 | 75 | 0.079 |
| mose | sam2 | gate_samurai_obj4_pr | 150 | -1.254 | -2.295 | -0.359 | 57 | 83 | 10 | 0.016 |
| mose | sam2 | gate_samurai_obj4_bf_pr | 150 | -0.062 | -0.964 | 0.837 | 65 | 75 | 10 | 0.667 |
| mose | samurai_objthr0 | sam2 | 150 | 0.473 | -0.436 | 1.514 | 74 | 66 | 10 | 0.904 |
| mose | samurai_objthr0 | oracle_sam2_t05_nobf | 150 | 1.838 | -0.130 | 3.926 | 91 | 51 | 8 | 0.003 |
| mose | samurai_objthr0 | oracle_sam2_t05_nobf_pr | 150 | 1.035 | -0.018 | 2.195 | 81 | 58 | 11 | 0.081 |
| mose | samurai_objthr0 | gate_sam2_obj2_pr | 150 | 0.655 | -0.252 | 1.702 | 80 | 60 | 10 | 0.448 |
| mose | samurai_objthr0 | gate_sam2_obj4_pr | 150 | 0.591 | -0.437 | 1.737 | 74 | 64 | 12 | 0.701 |
| mose | samurai_objthr0 | gate_sam2_obj4_bf_pr | 150 | 1.004 | -0.047 | 2.217 | 81 | 58 | 11 | 0.139 |
| mose | samurai_objthr0 | gate_sam2_anchor04_pr | 150 | 0.038 | -1.109 | 1.223 | 66 | 74 | 10 | 0.242 |
| mose | samurai_objthr0 | gate_samurai_obj4_pr | 150 | -0.780 | -1.921 | 0.355 | 38 | 56 | 56 | 0.032 |
| mose | samurai_objthr0 | gate_samurai_obj4_bf_pr | 150 | 0.411 | -0.264 | 1.238 | 44 | 39 | 67 | 0.546 |

## Contamination of used spatial memories (non-conditioning)

| model_name | dataset_name | n_uses | share_uses_gt_absent_memory | contam_iou_lt_0.1 | contam_iou_lt_0.3 | contam_iou_lt_0.5 | mean_gt_iou_used | mean_memory_age | share_memory_age_gt_6 | share_frames_kf_stable |
|---|---|---|---|---|---|---|---|---|---|---|
| sam2 | davis2017 | 22257 | 0.0139 | 0.0131 | 0.0362 | 0.0551 | 0.8708 | 3.4520 | 0.0000 | 0.0000 |
| samurai_objthr0 | davis2017 | 21839 | 0.0025 | 0.0103 | 0.0327 | 0.0511 | 0.8727 | 3.6854 | 0.0277 | 0.7272 |
| oracle_sam2_t05_nobf | davis2017 | 20927 | 0.0148 | 0.0000 | 0.0000 | 0.0000 | 0.9099 | 3.4525 | 0.0000 | 0.0000 |
| oracle_sam2_t05_nobf_pr | davis2017 | 21248 | 0.0145 | 0.0032 | 0.0070 | 0.0102 | 0.9010 | 3.4277 | 0.0000 | 0.0000 |
| gate_sam2_obj2_pr | davis2017 | 22177 | 0.0139 | 0.0112 | 0.0346 | 0.0533 | 0.8729 | 3.4501 | 0.0000 | 0.0000 |
| gate_sam2_obj4_pr | davis2017 | 21947 | 0.0141 | 0.0154 | 0.0379 | 0.0544 | 0.8736 | 3.4443 | 0.0000 | 0.0000 |
| gate_sam2_obj4_bf_pr | davis2017 | 22111 | 0.0151 | 0.0153 | 0.0381 | 0.0559 | 0.8716 | 3.4931 | 0.0067 | 0.0000 |
| gate_sam2_anchor04_pr | davis2017 | 21717 | 0.0142 | 0.0130 | 0.0363 | 0.0553 | 0.8726 | 3.4403 | 0.0000 | 0.0000 |
| gate_samurai_obj4_pr | davis2017 | 21045 | 0.0026 | 0.0094 | 0.0253 | 0.0407 | 0.8843 | 3.4222 | 0.0000 | 0.7303 |
| gate_samurai_obj4_bf_pr | davis2017 | 21676 | 0.0025 | 0.0071 | 0.0292 | 0.0455 | 0.8788 | 3.7943 | 0.0299 | 0.7303 |
| sam2 | mose | 133838 | 0.1520 | 0.0915 | 0.1162 | 0.1527 | 0.7471 | 3.4522 | 0.0000 | 0.0000 |
| samurai_objthr0 | mose | 128520 | 0.0671 | 0.0664 | 0.0923 | 0.1266 | 0.7676 | 5.6542 | 0.1183 | 0.5695 |
| oracle_sam2_t05_nobf | mose | 116019 | 0.1471 | 0.0000 | 0.0000 | 0.0000 | 0.8567 | 3.4545 | 0.0000 | 0.0000 |
| oracle_sam2_t05_nobf_pr | mose | 117241 | 0.1464 | 0.0170 | 0.0216 | 0.0286 | 0.8365 | 3.3808 | 0.0000 | 0.0000 |
| gate_sam2_obj2_pr | mose | 129163 | 0.1479 | 0.0890 | 0.1087 | 0.1424 | 0.7563 | 3.4334 | 0.0000 | 0.0000 |
| gate_sam2_obj4_pr | mose | 121793 | 0.1501 | 0.0757 | 0.0905 | 0.1176 | 0.7763 | 3.4016 | 0.0000 | 0.0000 |
| gate_sam2_obj4_bf_pr | mose | 131896 | 0.1581 | 0.0861 | 0.1033 | 0.1349 | 0.7607 | 4.2690 | 0.0771 | 0.0000 |
| gate_sam2_anchor04_pr | mose | 124787 | 0.1542 | 0.0938 | 0.1167 | 0.1524 | 0.7465 | 3.4155 | 0.0000 | 0.0000 |
| gate_samurai_obj4_pr | mose | 104438 | 0.0480 | 0.0597 | 0.0760 | 0.1021 | 0.7899 | 3.3103 | 0.0000 | 0.5694 |
| gate_samurai_obj4_bf_pr | mose | 124933 | 0.0399 | 0.0468 | 0.0663 | 0.0957 | 0.7926 | 7.9410 | 0.1632 | 0.5639 |

## Oracle sanity (uses of bad memories must be 0)

| model_name | dataset_name | n_uses | n_uses_of_bad_memory | n_uses_unjudged | share_frames_judged_bad |
|---|---|---|---|---|---|
| oracle_sam2_t05_nobf | davis2017 | 20927 | 0 | 0 | 0.0602 |
| oracle_sam2_t05_nobf | mose | 116019 | 0 | 0 | 0.1353 |
| oracle_sam2_t05_nobf_pr | davis2017 | 21248 | 213 | 0 | 0.0553 |
| oracle_sam2_t05_nobf_pr | mose | 117241 | 3536 | 0 | 0.1529 |
