# gated: gated_memsel_full

Videos finished by every model only.

## J&F (mean over objects, %)

| model_name | dataset_name | J | F | JF | n_objects | n_videos |
|---|---|---|---|---|---|---|
| sam2 | davis2017 | 86.73 | 92.72 | 89.72 | 61 | 30 |
| samurai_objthr0 | davis2017 | 85.91 | 91.98 | 88.94 | 61 | 30 |
| oracle_sam2_t05_nobf | davis2017 | 86.36 | 92.20 | 89.28 | 61 | 30 |
| gate_sam2_obj2 | davis2017 | 86.21 | 92.11 | 89.16 | 61 | 30 |
| gate_sam2_obj4 | davis2017 | 85.71 | 91.48 | 88.59 | 61 | 30 |
| gate_sam2_obj4_bf | davis2017 | 86.15 | 92.00 | 89.07 | 61 | 30 |
| gate_sam2_obj4_dropempty | davis2017 | 85.89 | 91.77 | 88.83 | 61 | 30 |
| gate_sam2_obj4_ptr | davis2017 | 85.61 | 91.54 | 88.57 | 61 | 30 |
| gate_sam2_anchor04 | davis2017 | 85.14 | 91.14 | 88.14 | 61 | 30 |
| gate_sam2_obj4_anchor04 | davis2017 | 84.64 | 90.42 | 87.53 | 61 | 30 |
| gate_samurai_obj4 | davis2017 | 85.65 | 91.29 | 88.47 | 61 | 30 |
| gate_samurai_obj4_bf | davis2017 | 85.88 | 91.66 | 88.77 | 61 | 30 |
| sam2 | mose | 74.20 | 81.51 | 77.85 | 368 | 150 |
| samurai_objthr0 | mose | 74.16 | 81.37 | 77.76 | 368 | 150 |
| oracle_sam2_t05_nobf | mose | 76.19 | 82.95 | 79.57 | 368 | 150 |
| gate_sam2_obj2 | mose | 73.37 | 80.37 | 76.87 | 368 | 150 |
| gate_sam2_obj4 | mose | 71.81 | 78.44 | 75.12 | 368 | 150 |
| gate_sam2_obj4_bf | mose | 73.06 | 79.93 | 76.50 | 368 | 150 |
| gate_sam2_obj4_dropempty | mose | 69.53 | 76.51 | 73.02 | 368 | 150 |
| gate_sam2_obj4_ptr | mose | 71.11 | 77.87 | 74.49 | 368 | 150 |
| gate_sam2_anchor04 | mose | 71.38 | 78.62 | 75.00 | 368 | 150 |
| gate_sam2_obj4_anchor04 | mose | 69.80 | 76.43 | 73.11 | 368 | 150 |
| gate_samurai_obj4 | mose | 71.20 | 78.00 | 74.60 | 368 | 150 |
| gate_samurai_obj4_bf | mose | 72.57 | 79.64 | 76.11 | 368 | 150 |

## Video-level paired J&F difference (model - baseline, J&F points)

| dataset_name | baseline | model_name | n_pairs | mean_diff | ci95_lo | ci95_hi | n_b_better | n_a_better | n_tie | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|
| davis2017 | sam2 | samurai_objthr0 | 30 | -0.286 | -1.318 | 0.509 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | oracle_sam2_t05_nobf | 30 | -0.187 | -0.662 | 0.159 | 3 | 5 | 22 | 0.484 |
| davis2017 | sam2 | gate_sam2_obj2 | 30 | -0.231 | -0.691 | 0.000 | 0 | 2 | 28 | 0.180 |
| davis2017 | sam2 | gate_sam2_obj4 | 30 | -0.458 | -1.388 | 0.013 | 2 | 2 | 26 | 0.715 |
| davis2017 | sam2 | gate_sam2_obj4_bf | 30 | -0.262 | -0.800 | 0.014 | 2 | 2 | 26 | 0.715 |
| davis2017 | sam2 | gate_sam2_obj4_dropempty | 30 | -0.308 | -1.373 | 0.440 | 2 | 2 | 26 | 0.715 |
| davis2017 | sam2 | gate_sam2_obj4_ptr | 30 | -0.466 | -1.410 | 0.013 | 2 | 2 | 26 | 0.715 |
| davis2017 | sam2 | gate_sam2_anchor04 | 30 | -0.874 | -1.969 | -0.000 | 2 | 4 | 24 | 0.116 |
| davis2017 | sam2 | gate_sam2_obj4_anchor04 | 30 | -1.113 | -2.597 | 0.003 | 4 | 4 | 22 | 0.327 |
| davis2017 | sam2 | gate_samurai_obj4 | 30 | -0.573 | -1.560 | -0.033 | 8 | 22 | 0 | 0.017 |
| davis2017 | sam2 | gate_samurai_obj4_bf | 30 | -0.365 | -1.476 | 0.422 | 8 | 22 | 0 | 0.038 |
| davis2017 | samurai_objthr0 | sam2 | 30 | 0.286 | -0.509 | 1.318 | 22 | 8 | 0 | 0.036 |
| davis2017 | samurai_objthr0 | oracle_sam2_t05_nobf | 30 | 0.098 | -0.355 | 0.658 | 21 | 9 | 0 | 0.152 |
| davis2017 | samurai_objthr0 | gate_sam2_obj2 | 30 | 0.055 | -0.531 | 0.605 | 22 | 8 | 0 | 0.038 |
| davis2017 | samurai_objthr0 | gate_sam2_obj4 | 30 | -0.173 | -0.635 | 0.121 | 21 | 9 | 0 | 0.140 |
| davis2017 | samurai_objthr0 | gate_sam2_obj4_bf | 30 | 0.023 | -0.534 | 0.493 | 22 | 8 | 0 | 0.036 |
| davis2017 | samurai_objthr0 | gate_sam2_obj4_dropempty | 30 | -0.022 | -0.153 | 0.107 | 20 | 10 | 0 | 0.328 |
| davis2017 | samurai_objthr0 | gate_sam2_obj4_ptr | 30 | -0.181 | -0.648 | 0.119 | 21 | 9 | 0 | 0.140 |
| davis2017 | samurai_objthr0 | gate_sam2_anchor04 | 30 | -0.589 | -1.613 | 0.197 | 21 | 9 | 0 | 0.146 |
| davis2017 | samurai_objthr0 | gate_sam2_obj4_anchor04 | 30 | -0.827 | -1.836 | -0.065 | 20 | 10 | 0 | 0.349 |
| davis2017 | samurai_objthr0 | gate_samurai_obj4 | 30 | -0.287 | -0.742 | -0.003 | 1 | 5 | 24 | 0.075 |
| davis2017 | samurai_objthr0 | gate_samurai_obj4_bf | 30 | -0.079 | -0.214 | 0.008 | 1 | 3 | 26 | 0.273 |
| mose | sam2 | samurai_objthr0 | 150 | -0.473 | -1.514 | 0.436 | 66 | 74 | 10 | 0.904 |
| mose | sam2 | oracle_sam2_t05_nobf | 150 | 1.365 | -0.273 | 3.129 | 65 | 28 | 57 | 0.001 |
| mose | sam2 | gate_sam2_obj2 | 150 | -0.768 | -1.749 | 0.094 | 27 | 39 | 84 | 0.046 |
| mose | sam2 | gate_sam2_obj4 | 150 | -2.780 | -4.891 | -0.835 | 33 | 61 | 56 | 0.000 |
| mose | sam2 | gate_sam2_obj4_bf | 150 | -1.732 | -3.472 | -0.168 | 40 | 54 | 56 | 0.036 |
| mose | sam2 | gate_sam2_obj4_dropempty | 150 | -5.894 | -8.106 | -3.956 | 24 | 80 | 46 | 0.000 |
| mose | sam2 | gate_sam2_obj4_ptr | 150 | -2.889 | -5.296 | -0.628 | 35 | 61 | 54 | 0.001 |
| mose | sam2 | gate_sam2_anchor04 | 150 | -4.976 | -7.511 | -2.665 | 22 | 60 | 68 | 0.000 |
| mose | sam2 | gate_sam2_obj4_anchor04 | 150 | -6.523 | -9.326 | -3.865 | 31 | 82 | 37 | 0.000 |
| mose | sam2 | gate_samurai_obj4 | 150 | -3.607 | -5.659 | -1.748 | 45 | 97 | 8 | 0.000 |
| mose | sam2 | gate_samurai_obj4_bf | 150 | -2.416 | -4.277 | -0.758 | 54 | 88 | 8 | 0.005 |
| mose | samurai_objthr0 | sam2 | 150 | 0.473 | -0.436 | 1.514 | 74 | 66 | 10 | 0.904 |
| mose | samurai_objthr0 | oracle_sam2_t05_nobf | 150 | 1.838 | -0.130 | 3.926 | 91 | 51 | 8 | 0.003 |
| mose | samurai_objthr0 | gate_sam2_obj2 | 150 | -0.294 | -1.656 | 1.148 | 70 | 71 | 9 | 0.292 |
| mose | samurai_objthr0 | gate_sam2_obj4 | 150 | -2.307 | -4.748 | 0.011 | 63 | 78 | 9 | 0.007 |
| mose | samurai_objthr0 | gate_sam2_obj4_bf | 150 | -1.259 | -3.351 | 0.756 | 67 | 75 | 8 | 0.105 |
| mose | samurai_objthr0 | gate_sam2_obj4_dropempty | 150 | -5.421 | -7.707 | -3.415 | 50 | 92 | 8 | 0.000 |
| mose | samurai_objthr0 | gate_sam2_obj4_ptr | 150 | -2.416 | -5.115 | 0.144 | 66 | 77 | 7 | 0.016 |
| mose | samurai_objthr0 | gate_sam2_anchor04 | 150 | -4.503 | -7.387 | -1.778 | 55 | 86 | 9 | 0.000 |
| mose | samurai_objthr0 | gate_sam2_obj4_anchor04 | 150 | -6.050 | -9.159 | -3.041 | 47 | 94 | 9 | 0.000 |
| mose | samurai_objthr0 | gate_samurai_obj4 | 150 | -3.134 | -5.428 | -1.024 | 34 | 70 | 46 | 0.000 |
| mose | samurai_objthr0 | gate_samurai_obj4_bf | 150 | -1.942 | -4.104 | 0.046 | 39 | 55 | 56 | 0.050 |

## Contamination of used spatial memories (non-conditioning)

| model_name | dataset_name | n_uses | share_uses_gt_absent_memory | contam_iou_lt_0.1 | contam_iou_lt_0.3 | contam_iou_lt_0.5 | mean_gt_iou_used | mean_memory_age | share_memory_age_gt_6 | share_frames_kf_stable |
|---|---|---|---|---|---|---|---|---|---|---|
| sam2 | davis2017 | 22257 | 0.0139 | 0.0131 | 0.0362 | 0.0551 | 0.8708 | 3.4520 | 0.0000 | 0.0000 |
| samurai_objthr0 | davis2017 | 21839 | 0.0025 | 0.0103 | 0.0327 | 0.0511 | 0.8727 | 3.6854 | 0.0277 | 0.7272 |
| oracle_sam2_t05_nobf | davis2017 | 20927 | 0.0148 | 0.0000 | 0.0000 | 0.0000 | 0.9099 | 3.4525 | 0.0000 | 0.0000 |
| gate_sam2_obj2 | davis2017 | 22167 | 0.0139 | 0.0155 | 0.0387 | 0.0582 | 0.8699 | 3.4518 | 0.0000 | 0.0000 |
| gate_sam2_obj4 | davis2017 | 21879 | 0.0141 | 0.0180 | 0.0396 | 0.0564 | 0.8722 | 3.4512 | 0.0000 | 0.0000 |
| gate_sam2_obj4_bf | davis2017 | 22081 | 0.0156 | 0.0144 | 0.0363 | 0.0551 | 0.8729 | 3.5056 | 0.0081 | 0.0000 |
| gate_sam2_obj4_dropempty | davis2017 | 21192 | 0.0000 | 0.0005 | 0.0225 | 0.0395 | 0.8878 | 3.4538 | 0.0000 | 0.0000 |
| gate_sam2_obj4_ptr | davis2017 | 21849 | 0.0141 | 0.0167 | 0.0386 | 0.0551 | 0.8734 | 3.4511 | 0.0000 | 0.0000 |
| gate_sam2_anchor04 | davis2017 | 21825 | 0.0142 | 0.0228 | 0.0464 | 0.0646 | 0.8640 | 3.4511 | 0.0000 | 0.0000 |
| gate_sam2_obj4_anchor04 | davis2017 | 21551 | 0.0143 | 0.0233 | 0.0447 | 0.0606 | 0.8683 | 3.4514 | 0.0000 | 0.0000 |
| gate_samurai_obj4 | davis2017 | 20827 | 0.0026 | 0.0055 | 0.0212 | 0.0363 | 0.8889 | 3.4262 | 0.0000 | 0.7232 |
| gate_samurai_obj4_bf | davis2017 | 21468 | 0.0025 | 0.0029 | 0.0250 | 0.0410 | 0.8835 | 3.8240 | 0.0312 | 0.7232 |
| sam2 | mose | 133838 | 0.1520 | 0.0915 | 0.1162 | 0.1527 | 0.7471 | 3.4522 | 0.0000 | 0.0000 |
| samurai_objthr0 | mose | 128520 | 0.0671 | 0.0664 | 0.0923 | 0.1266 | 0.7676 | 5.6542 | 0.1183 | 0.5695 |
| oracle_sam2_t05_nobf | mose | 116019 | 0.1471 | 0.0000 | 0.0000 | 0.0000 | 0.8567 | 3.4545 | 0.0000 | 0.0000 |
| gate_sam2_obj2 | mose | 127255 | 0.1454 | 0.0977 | 0.1149 | 0.1480 | 0.7511 | 3.4522 | 0.0000 | 0.0000 |
| gate_sam2_obj4 | mose | 114002 | 0.1534 | 0.0955 | 0.1047 | 0.1279 | 0.7670 | 3.4529 | 0.0000 | 0.0000 |
| gate_sam2_obj4_bf | mose | 129493 | 0.1596 | 0.0968 | 0.1136 | 0.1449 | 0.7511 | 5.7458 | 0.1215 | 0.0000 |
| gate_sam2_obj4_dropempty | mose | 91853 | 0.0071 | 0.0425 | 0.0523 | 0.0765 | 0.8123 | 3.4603 | 0.0000 | 0.0000 |
| gate_sam2_obj4_ptr | mose | 119221 | 0.1553 | 0.1323 | 0.1431 | 0.1668 | 0.7334 | 3.4535 | 0.0000 | 0.0000 |
| gate_sam2_anchor04 | mose | 127418 | 0.1521 | 0.1251 | 0.1484 | 0.1836 | 0.7199 | 3.4530 | 0.0000 | 0.0000 |
| gate_sam2_obj4_anchor04 | mose | 110231 | 0.1578 | 0.1140 | 0.1229 | 0.1451 | 0.7505 | 3.4536 | 0.0000 | 0.0000 |
| gate_samurai_obj4 | mose | 93199 | 0.0352 | 0.0476 | 0.0573 | 0.0800 | 0.8084 | 3.3534 | 0.0000 | 0.5093 |
| gate_samurai_obj4_bf | mose | 120861 | 0.0295 | 0.0424 | 0.0599 | 0.0909 | 0.7959 | 9.8896 | 0.1993 | 0.5267 |

## Oracle sanity (uses of bad memories must be 0)

| model_name | dataset_name | n_uses | n_uses_of_bad_memory | n_uses_unjudged | share_frames_judged_bad |
|---|---|---|---|---|---|
| oracle_sam2_t05_nobf | davis2017 | 20927 | 0 | 0 | 0.0602 |
| oracle_sam2_t05_nobf | mose | 116019 | 0 | 0 | 0.1353 |
