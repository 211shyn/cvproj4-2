# ranker: mask_ranker_eval

Videos finished by every model only.

## J&F (mean over objects, %)

| model_name | dataset_name | J | F | JF | n_objects | n_videos |
|---|---|---|---|---|---|---|
| sam2 | davis2017 | 86.73 | 92.72 | 89.72 | 61 | 30 |
| samurai_objthr0 | davis2017 | 85.91 | 91.98 | 88.94 | 61 | 30 |
| maskoracle_sam2 | davis2017 | 87.89 | 94.17 | 91.03 | 61 | 30 |
| maskoracle_samurai | davis2017 | 88.13 | 94.51 | 91.32 | 61 | 30 |
| ranker_samurai_r0 | davis2017 | 85.81 | 92.00 | 88.91 | 61 | 30 |
| ranker_sam2_r0 | davis2017 | 85.67 | 91.57 | 88.62 | 61 | 30 |
| sam2 | mose | 74.20 | 81.51 | 77.85 | 368 | 150 |
| samurai_objthr0 | mose | 74.16 | 81.37 | 77.76 | 368 | 150 |
| maskoracle_sam2 | mose | 80.16 | 87.09 | 83.62 | 368 | 150 |
| maskoracle_samurai | mose | 79.69 | 86.61 | 83.15 | 368 | 150 |
| ranker_samurai_r0 | mose | 73.86 | 81.09 | 77.47 | 368 | 150 |
| ranker_sam2_r0 | mose | 74.41 | 81.80 | 78.11 | 368 | 150 |

## Video-level paired J&F difference (model - baseline, J&F points)

| dataset_name | baseline | model_name | n_pairs | mean_diff | ci95_lo | ci95_hi | n_b_better | n_a_better | n_tie | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|
| davis2017 | samurai_objthr0 | sam2 | 30 | 0.286 | -0.509 | 1.318 | 22 | 8 | 0 | 0.036 |
| davis2017 | samurai_objthr0 | maskoracle_sam2 | 30 | 1.159 | 0.380 | 2.377 | 29 | 1 | 0 | 0.000 |
| davis2017 | samurai_objthr0 | maskoracle_samurai | 30 | 1.360 | 0.607 | 2.545 | 30 | 0 | 0 | 0.000 |
| davis2017 | samurai_objthr0 | ranker_samurai_r0 | 30 | 0.006 | -0.190 | 0.148 | 22 | 8 | 0 | 0.009 |
| davis2017 | samurai_objthr0 | ranker_sam2_r0 | 30 | -0.206 | -0.704 | 0.137 | 20 | 10 | 0 | 0.100 |
| davis2017 | sam2 | samurai_objthr0 | 30 | -0.286 | -1.318 | 0.509 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | maskoracle_sam2 | 30 | 0.874 | 0.531 | 1.267 | 30 | 0 | 0 | 0.000 |
| davis2017 | sam2 | maskoracle_samurai | 30 | 1.075 | 0.548 | 1.801 | 30 | 0 | 0 | 0.000 |
| davis2017 | sam2 | ranker_samurai_r0 | 30 | -0.279 | -1.287 | 0.436 | 12 | 18 | 0 | 0.655 |
| davis2017 | sam2 | ranker_sam2_r0 | 30 | -0.492 | -1.329 | -0.009 | 12 | 12 | 6 | 0.391 |
| mose | samurai_objthr0 | sam2 | 150 | 0.473 | -0.436 | 1.514 | 74 | 66 | 10 | 0.904 |
| mose | samurai_objthr0 | maskoracle_sam2 | 150 | 5.459 | 3.650 | 7.395 | 131 | 13 | 6 | 0.000 |
| mose | samurai_objthr0 | maskoracle_samurai | 150 | 4.613 | 3.384 | 6.027 | 131 | 5 | 14 | 0.000 |
| mose | samurai_objthr0 | ranker_samurai_r0 | 150 | -0.066 | -1.206 | 1.187 | 55 | 63 | 32 | 0.251 |
| mose | samurai_objthr0 | ranker_sam2_r0 | 150 | 0.864 | -0.520 | 2.505 | 68 | 74 | 8 | 0.501 |
| mose | sam2 | samurai_objthr0 | 150 | -0.473 | -1.514 | 0.436 | 66 | 74 | 10 | 0.904 |
| mose | sam2 | maskoracle_sam2 | 150 | 4.985 | 3.363 | 6.760 | 131 | 5 | 14 | 0.000 |
| mose | sam2 | maskoracle_samurai | 150 | 4.140 | 2.548 | 5.735 | 125 | 19 | 6 | 0.000 |
| mose | sam2 | ranker_samurai_r0 | 150 | -0.540 | -2.046 | 0.997 | 62 | 80 | 8 | 0.140 |
| mose | sam2 | ranker_sam2_r0 | 150 | 0.391 | -0.630 | 1.709 | 50 | 71 | 29 | 0.292 |

## Contamination of used spatial memories (non-conditioning)

| model_name | dataset_name | n_uses | share_uses_gt_absent_memory | contam_iou_lt_0.1 | contam_iou_lt_0.3 | contam_iou_lt_0.5 | mean_gt_iou_used | mean_memory_age | share_memory_age_gt_6 | share_frames_kf_stable |
|---|---|---|---|---|---|---|---|---|---|---|
| sam2 | davis2017 | 22257 | 0.0139 | 0.0131 | 0.0362 | 0.0551 | 0.8708 | 3.4520 | 0.0000 | 0.0000 |
| samurai_objthr0 | davis2017 | 21839 | 0.0025 | 0.0103 | 0.0327 | 0.0511 | 0.8727 | 3.6854 | 0.0277 | 0.7272 |
| maskoracle_sam2 | davis2017 | 22257 | 0.0139 | 0.0104 | 0.0332 | 0.0464 | 0.8813 | 3.4520 | 0.0000 | 0.0000 |
| maskoracle_samurai | davis2017 | 21768 | 0.0025 | 0.0021 | 0.0222 | 0.0335 | 0.8903 | 3.7243 | 0.0296 | 0.7150 |
| ranker_samurai_r0 | davis2017 | 21835 | 0.0025 | 0.0106 | 0.0328 | 0.0512 | 0.8730 | 3.6979 | 0.0292 | 0.7227 |
| ranker_sam2_r0 | davis2017 | 22257 | 0.0139 | 0.0208 | 0.0447 | 0.0631 | 0.8647 | 3.4520 | 0.0000 | 0.0000 |
| sam2 | mose | 133838 | 0.1520 | 0.0915 | 0.1162 | 0.1527 | 0.7471 | 3.4522 | 0.0000 | 0.0000 |
| samurai_objthr0 | mose | 128520 | 0.0671 | 0.0664 | 0.0923 | 0.1266 | 0.7676 | 5.6542 | 0.1183 | 0.5695 |
| maskoracle_sam2 | mose | 133838 | 0.1520 | 0.0344 | 0.0505 | 0.0760 | 0.8163 | 3.4522 | 0.0000 | 0.0000 |
| maskoracle_samurai | mose | 128289 | 0.0672 | 0.0181 | 0.0313 | 0.0523 | 0.8348 | 5.8384 | 0.1362 | 0.5352 |
| ranker_samurai_r0 | mose | 128498 | 0.0654 | 0.0680 | 0.0930 | 0.1341 | 0.7635 | 5.7580 | 0.1294 | 0.5528 |
| ranker_sam2_r0 | mose | 133838 | 0.1520 | 0.0844 | 0.1115 | 0.1536 | 0.7486 | 3.4522 | 0.0000 | 0.0000 |

## Oracle sanity (uses of bad memories must be 0)

n/a
