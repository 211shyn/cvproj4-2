# objgate: objscore_sweep_full

Videos finished by every model only.

## J&F (mean over objects, %)

| model_name | dataset_name | J | F | JF | n_objects | n_videos |
|---|---|---|---|---|---|---|
| sam2 | davis2017 | 86.73 | 92.72 | 89.72 | 61 | 30 |
| samurai_objthr0 | davis2017 | 85.91 | 91.98 | 88.94 | 61 | 30 |
| objgate_1 | davis2017 | 85.91 | 91.98 | 88.94 | 61 | 30 |
| objgate_2 | davis2017 | 85.93 | 91.98 | 88.95 | 61 | 30 |
| objgate_3 | davis2017 | 85.95 | 91.96 | 88.96 | 61 | 30 |
| objgate_4 | davis2017 | 85.77 | 91.78 | 88.77 | 61 | 30 |
| objgate_5 | davis2017 | 85.46 | 91.34 | 88.40 | 61 | 30 |
| objgate_6 | davis2017 | 85.48 | 91.37 | 88.42 | 61 | 30 |
| sam2 | mose | 74.20 | 81.51 | 77.85 | 368 | 150 |
| samurai_objthr0 | mose | 74.16 | 81.37 | 77.76 | 368 | 150 |
| objgate_1 | mose | 74.37 | 81.58 | 77.97 | 368 | 150 |
| objgate_2 | mose | 74.40 | 81.63 | 78.02 | 368 | 150 |
| objgate_3 | mose | 74.20 | 81.43 | 77.82 | 368 | 150 |
| objgate_4 | mose | 74.43 | 81.71 | 78.07 | 368 | 150 |
| objgate_5 | mose | 73.36 | 80.58 | 76.97 | 368 | 150 |
| objgate_6 | mose | 72.94 | 80.20 | 76.57 | 368 | 150 |

## Video-level paired J&F difference (model - baseline, J&F points)

| dataset_name | baseline | model_name | n_pairs | mean_diff | ci95_lo | ci95_hi | n_b_better | n_a_better | n_tie | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|
| davis2017 | samurai_objthr0 | sam2 | 30 | 0.286 | -0.509 | 1.318 | 22 | 8 | 0 | 0.036 |
| davis2017 | samurai_objthr0 | objgate_1 | 30 | -0.000 | -0.000 | 0.000 | 0 | 1 | 29 | 0.317 |
| davis2017 | samurai_objthr0 | objgate_2 | 30 | 0.004 | -0.000 | 0.013 | 2 | 1 | 27 | 0.285 |
| davis2017 | samurai_objthr0 | objgate_3 | 30 | -0.001 | -0.045 | 0.041 | 1 | 2 | 27 | 0.593 |
| davis2017 | samurai_objthr0 | objgate_4 | 30 | -0.073 | -0.211 | 0.006 | 1 | 3 | 26 | 0.273 |
| davis2017 | samurai_objthr0 | objgate_5 | 30 | -0.304 | -0.801 | 0.000 | 1 | 4 | 25 | 0.138 |
| davis2017 | samurai_objthr0 | objgate_6 | 30 | -0.290 | -0.787 | 0.024 | 5 | 4 | 21 | 0.767 |
| davis2017 | sam2 | samurai_objthr0 | 30 | -0.286 | -1.318 | 0.509 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | objgate_1 | 30 | -0.286 | -1.318 | 0.509 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | objgate_2 | 30 | -0.281 | -1.303 | 0.510 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | objgate_3 | 30 | -0.287 | -1.277 | 0.463 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | objgate_4 | 30 | -0.359 | -1.503 | 0.467 | 8 | 22 | 0 | 0.038 |
| davis2017 | sam2 | objgate_5 | 30 | -0.589 | -1.653 | -0.016 | 8 | 22 | 0 | 0.017 |
| davis2017 | sam2 | objgate_6 | 30 | -0.575 | -1.642 | -0.001 | 11 | 19 | 0 | 0.146 |
| mose | samurai_objthr0 | sam2 | 150 | 0.473 | -0.436 | 1.514 | 74 | 66 | 10 | 0.904 |
| mose | samurai_objthr0 | objgate_1 | 150 | 0.459 | -0.056 | 1.199 | 28 | 16 | 106 | 0.199 |
| mose | samurai_objthr0 | objgate_2 | 150 | 0.416 | -0.264 | 1.217 | 30 | 26 | 94 | 0.374 |
| mose | samurai_objthr0 | objgate_3 | 150 | 0.307 | -0.350 | 1.117 | 37 | 32 | 81 | 0.898 |
| mose | samurai_objthr0 | objgate_4 | 150 | 0.476 | -0.220 | 1.309 | 43 | 40 | 67 | 0.595 |
| mose | samurai_objthr0 | objgate_5 | 150 | -0.297 | -1.540 | 1.105 | 45 | 61 | 44 | 0.044 |
| mose | samurai_objthr0 | objgate_6 | 150 | -0.941 | -2.540 | 0.661 | 47 | 70 | 33 | 0.023 |
| mose | sam2 | samurai_objthr0 | 150 | -0.473 | -1.514 | 0.436 | 66 | 74 | 10 | 0.904 |
| mose | sam2 | objgate_1 | 150 | -0.015 | -0.866 | 0.816 | 64 | 76 | 10 | 0.897 |
| mose | sam2 | objgate_2 | 150 | -0.057 | -0.940 | 0.807 | 64 | 76 | 10 | 0.662 |
| mose | sam2 | objgate_3 | 150 | -0.166 | -1.072 | 0.700 | 62 | 78 | 10 | 0.348 |
| mose | sam2 | objgate_4 | 150 | 0.002 | -0.842 | 0.859 | 65 | 75 | 10 | 0.683 |
| mose | sam2 | objgate_5 | 150 | -0.771 | -1.954 | 0.521 | 59 | 80 | 11 | 0.024 |
| mose | sam2 | objgate_6 | 150 | -1.415 | -2.938 | 0.035 | 54 | 85 | 11 | 0.007 |

## Contamination of used spatial memories (non-conditioning)

| model_name | dataset_name | n_uses | share_uses_gt_absent_memory | contam_iou_lt_0.1 | contam_iou_lt_0.3 | contam_iou_lt_0.5 | mean_gt_iou_used | mean_memory_age | share_memory_age_gt_6 | share_frames_kf_stable |
|---|---|---|---|---|---|---|---|---|---|---|
| sam2 | davis2017 | 22257 | 0.0139 | 0.0131 | 0.0362 | 0.0551 | 0.8708 | 3.4520 | 0.0000 | 0.0000 |
| samurai_objthr0 | davis2017 | 21839 | 0.0025 | 0.0103 | 0.0327 | 0.0511 | 0.8727 | 3.6854 | 0.0277 | 0.7272 |
| objgate_1 | davis2017 | 21839 | 0.0025 | 0.0103 | 0.0326 | 0.0500 | 0.8730 | 3.6933 | 0.0281 | 0.7272 |
| objgate_2 | davis2017 | 21830 | 0.0025 | 0.0096 | 0.0320 | 0.0492 | 0.8739 | 3.7119 | 0.0294 | 0.7272 |
| objgate_3 | davis2017 | 21795 | 0.0025 | 0.0086 | 0.0310 | 0.0491 | 0.8751 | 3.7450 | 0.0303 | 0.7272 |
| objgate_4 | davis2017 | 21676 | 0.0025 | 0.0071 | 0.0292 | 0.0455 | 0.8788 | 3.7943 | 0.0299 | 0.7303 |
| objgate_5 | davis2017 | 21317 | 0.0025 | 0.0037 | 0.0261 | 0.0422 | 0.8840 | 3.6648 | 0.0243 | 0.7303 |
| objgate_6 | davis2017 | 21317 | 0.0025 | 0.0036 | 0.0256 | 0.0422 | 0.8849 | 3.7599 | 0.0341 | 0.7308 |
| sam2 | mose | 133838 | 0.1520 | 0.0915 | 0.1162 | 0.1527 | 0.7471 | 3.4522 | 0.0000 | 0.0000 |
| samurai_objthr0 | mose | 128520 | 0.0671 | 0.0664 | 0.0923 | 0.1266 | 0.7676 | 5.6542 | 0.1183 | 0.5695 |
| objgate_1 | mose | 127937 | 0.0525 | 0.0648 | 0.0904 | 0.1234 | 0.7704 | 6.8463 | 0.1275 | 0.5643 |
| objgate_2 | mose | 127258 | 0.0485 | 0.0581 | 0.0827 | 0.1152 | 0.7773 | 7.0746 | 0.1347 | 0.5632 |
| objgate_3 | mose | 126413 | 0.0436 | 0.0567 | 0.0797 | 0.1104 | 0.7811 | 7.4060 | 0.1455 | 0.5652 |
| objgate_4 | mose | 124885 | 0.0406 | 0.0467 | 0.0661 | 0.0946 | 0.7932 | 7.9265 | 0.1628 | 0.5650 |
| objgate_5 | mose | 121911 | 0.0372 | 0.0477 | 0.0649 | 0.0914 | 0.7950 | 8.8012 | 0.1884 | 0.5691 |
| objgate_6 | mose | 115984 | 0.0377 | 0.0428 | 0.0561 | 0.0832 | 0.8050 | 9.6125 | 0.2231 | 0.5700 |

## Oracle sanity (uses of bad memories must be 0)

n/a
