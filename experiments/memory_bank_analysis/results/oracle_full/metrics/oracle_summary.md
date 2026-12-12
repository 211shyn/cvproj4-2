# Oracle memory selection: oracle_full

Videos finished by every model only.

## J&F (mean over objects, %)

| model_name | dataset_name | J | F | JF | n_objects | n_videos |
|---|---|---|---|---|---|---|
| sam2 | davis2017 | 86.73 | 92.72 | 89.72 | 61 | 30 |
| samurai | davis2017 | 85.91 | 91.98 | 88.94 | 61 | 30 |
| samurai_objthr0 | davis2017 | 85.91 | 91.98 | 88.94 | 61 | 30 |
| oracle_samurai_t01 | davis2017 | 86.93 | 93.05 | 89.99 | 61 | 30 |
| oracle_samurai_t03 | davis2017 | 86.93 | 93.00 | 89.96 | 61 | 30 |
| oracle_samurai_t05 | davis2017 | 86.88 | 92.89 | 89.88 | 61 | 30 |
| oracle_sam2_t01 | davis2017 | 86.94 | 93.10 | 90.02 | 61 | 30 |
| oracle_sam2_t03 | davis2017 | 86.96 | 93.05 | 90.01 | 61 | 30 |
| oracle_sam2_t05 | davis2017 | 86.91 | 92.91 | 89.91 | 61 | 30 |
| oracle_samurai_t05_ptr | davis2017 | 86.90 | 92.94 | 89.92 | 61 | 30 |
| oracle_samurai_objthr0_t05 | davis2017 | 86.88 | 92.87 | 89.87 | 61 | 30 |
| sam2 | mose | 74.20 | 81.51 | 77.85 | 368 | 150 |
| samurai | mose | 71.95 | 79.53 | 75.74 | 368 | 150 |
| samurai_objthr0 | mose | 74.16 | 81.37 | 77.76 | 368 | 150 |
| oracle_samurai_t01 | mose | 73.92 | 81.26 | 77.59 | 368 | 150 |
| oracle_samurai_t03 | mose | 73.94 | 81.14 | 77.54 | 368 | 150 |
| oracle_samurai_t05 | mose | 73.82 | 80.79 | 77.30 | 368 | 150 |
| oracle_sam2_t01 | mose | 76.58 | 83.71 | 80.15 | 368 | 150 |
| oracle_sam2_t03 | mose | 76.61 | 83.64 | 80.12 | 368 | 150 |
| oracle_sam2_t05 | mose | 76.87 | 83.67 | 80.27 | 368 | 150 |
| oracle_samurai_t05_ptr | mose | 74.65 | 81.71 | 78.18 | 368 | 150 |
| oracle_samurai_objthr0_t05 | mose | 76.47 | 83.21 | 79.84 | 368 | 150 |

## Video-level paired J&F difference (model - baseline, J&F points)

| dataset_name | baseline | model_name | n_pairs | mean_diff | ci95_lo | ci95_hi | n_b_better | n_a_better | n_tie | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|
| davis2017 | samurai | sam2 | 30 | 0.287 | -0.508 | 1.318 | 22 | 8 | 0 | 0.040 |
| davis2017 | samurai | samurai_objthr0 | 30 | 0.001 | -0.006 | 0.008 | 3 | 3 | 24 | 0.917 |
| davis2017 | samurai | oracle_samurai_t01 | 30 | 0.427 | -0.000 | 1.277 | 2 | 1 | 27 | 0.285 |
| davis2017 | samurai | oracle_samurai_t03 | 30 | 0.409 | -0.075 | 1.293 | 4 | 2 | 24 | 0.345 |
| davis2017 | samurai | oracle_samurai_t05 | 30 | 0.355 | -0.152 | 1.246 | 4 | 4 | 22 | 1.000 |
| davis2017 | samurai | oracle_sam2_t01 | 30 | 0.480 | -0.007 | 1.367 | 22 | 8 | 0 | 0.038 |
| davis2017 | samurai | oracle_sam2_t03 | 30 | 0.472 | -0.030 | 1.368 | 22 | 8 | 0 | 0.038 |
| davis2017 | samurai | oracle_sam2_t05 | 30 | 0.410 | -0.133 | 1.313 | 22 | 8 | 0 | 0.047 |
| davis2017 | samurai | oracle_samurai_t05_ptr | 30 | 0.373 | -0.146 | 1.298 | 3 | 5 | 22 | 0.889 |
| davis2017 | samurai | oracle_samurai_objthr0_t05 | 30 | 0.349 | -0.157 | 1.238 | 5 | 6 | 19 | 0.790 |
| davis2017 | sam2 | samurai | 30 | -0.287 | -1.318 | 0.508 | 8 | 22 | 0 | 0.040 |
| davis2017 | sam2 | samurai_objthr0 | 30 | -0.286 | -1.318 | 0.509 | 8 | 22 | 0 | 0.036 |
| davis2017 | sam2 | oracle_samurai_t01 | 30 | 0.140 | -0.130 | 0.585 | 9 | 21 | 0 | 0.135 |
| davis2017 | sam2 | oracle_samurai_t03 | 30 | 0.122 | -0.170 | 0.576 | 9 | 21 | 0 | 0.129 |
| davis2017 | sam2 | oracle_samurai_t05 | 30 | 0.068 | -0.177 | 0.433 | 9 | 21 | 0 | 0.092 |
| davis2017 | sam2 | oracle_sam2_t01 | 30 | 0.193 | 0.000 | 0.570 | 3 | 0 | 27 | 0.109 |
| davis2017 | sam2 | oracle_sam2_t03 | 30 | 0.186 | -0.046 | 0.579 | 4 | 1 | 25 | 0.345 |
| davis2017 | sam2 | oracle_sam2_t05 | 30 | 0.124 | -0.066 | 0.430 | 5 | 3 | 22 | 0.779 |
| davis2017 | sam2 | oracle_samurai_t05_ptr | 30 | 0.087 | -0.179 | 0.474 | 9 | 21 | 0 | 0.129 |
| davis2017 | sam2 | oracle_samurai_objthr0_t05 | 30 | 0.063 | -0.181 | 0.427 | 9 | 21 | 0 | 0.088 |
| davis2017 | samurai_objthr0 | sam2 | 30 | 0.286 | -0.509 | 1.318 | 22 | 8 | 0 | 0.036 |
| davis2017 | samurai_objthr0 | samurai | 30 | -0.001 | -0.008 | 0.006 | 3 | 3 | 24 | 0.917 |
| davis2017 | samurai_objthr0 | oracle_samurai_t01 | 30 | 0.426 | -0.001 | 1.276 | 4 | 4 | 22 | 0.401 |
| davis2017 | samurai_objthr0 | oracle_samurai_t03 | 30 | 0.408 | -0.075 | 1.292 | 5 | 5 | 20 | 0.508 |
| davis2017 | samurai_objthr0 | oracle_samurai_t05 | 30 | 0.354 | -0.153 | 1.246 | 5 | 6 | 19 | 0.929 |
| davis2017 | samurai_objthr0 | oracle_sam2_t01 | 30 | 0.479 | -0.006 | 1.364 | 22 | 8 | 0 | 0.035 |
| davis2017 | samurai_objthr0 | oracle_sam2_t03 | 30 | 0.471 | -0.029 | 1.366 | 22 | 8 | 0 | 0.036 |
| davis2017 | samurai_objthr0 | oracle_sam2_t05 | 30 | 0.409 | -0.133 | 1.312 | 22 | 8 | 0 | 0.043 |
| davis2017 | samurai_objthr0 | oracle_samurai_t05_ptr | 30 | 0.372 | -0.148 | 1.300 | 4 | 7 | 19 | 0.534 |
| davis2017 | samurai_objthr0 | oracle_samurai_objthr0_t05 | 30 | 0.348 | -0.159 | 1.238 | 3 | 5 | 22 | 0.575 |
| mose | samurai | sam2 | 150 | 3.430 | 1.529 | 5.633 | 92 | 53 | 5 | 0.001 |
| mose | samurai | samurai_objthr0 | 150 | 2.957 | 1.312 | 4.993 | 62 | 28 | 60 | 0.000 |
| mose | samurai | oracle_samurai_t01 | 150 | 1.623 | 0.376 | 2.943 | 53 | 20 | 77 | 0.000 |
| mose | samurai | oracle_samurai_t03 | 150 | 1.266 | -0.185 | 2.733 | 54 | 27 | 69 | 0.001 |
| mose | samurai | oracle_samurai_t05 | 150 | 1.140 | -0.344 | 2.655 | 66 | 37 | 47 | 0.005 |
| mose | samurai | oracle_sam2_t01 | 150 | 5.508 | 3.428 | 7.886 | 103 | 42 | 5 | 0.000 |
| mose | samurai | oracle_sam2_t03 | 150 | 5.258 | 2.987 | 7.750 | 101 | 44 | 5 | 0.000 |
| mose | samurai | oracle_sam2_t05 | 150 | 5.645 | 3.366 | 8.198 | 106 | 39 | 5 | 0.000 |
| mose | samurai | oracle_samurai_t05_ptr | 150 | 2.088 | 0.211 | 4.020 | 75 | 30 | 45 | 0.000 |
| mose | samurai | oracle_samurai_objthr0_t05 | 150 | 5.034 | 2.925 | 7.372 | 87 | 32 | 31 | 0.000 |
| mose | sam2 | samurai | 150 | -3.430 | -5.633 | -1.529 | 53 | 92 | 5 | 0.001 |
| mose | sam2 | samurai_objthr0 | 150 | -0.473 | -1.514 | 0.436 | 66 | 74 | 10 | 0.904 |
| mose | sam2 | oracle_samurai_t01 | 150 | -1.807 | -3.823 | 0.040 | 61 | 84 | 5 | 0.229 |
| mose | sam2 | oracle_samurai_t03 | 150 | -2.165 | -4.280 | -0.221 | 61 | 84 | 5 | 0.178 |
| mose | sam2 | oracle_samurai_t05 | 150 | -2.290 | -4.462 | -0.278 | 63 | 82 | 5 | 0.212 |
| mose | sam2 | oracle_sam2_t01 | 150 | 2.078 | 1.113 | 3.155 | 52 | 13 | 85 | 0.000 |
| mose | sam2 | oracle_sam2_t03 | 150 | 1.828 | 0.551 | 3.098 | 60 | 13 | 77 | 0.000 |
| mose | sam2 | oracle_sam2_t05 | 150 | 2.215 | 0.693 | 3.888 | 68 | 24 | 58 | 0.000 |
| mose | sam2 | oracle_samurai_t05_ptr | 150 | -1.343 | -3.357 | 0.488 | 72 | 73 | 5 | 0.866 |
| mose | sam2 | oracle_samurai_objthr0_t05 | 150 | 1.604 | 0.062 | 3.218 | 80 | 62 | 8 | 0.007 |
| mose | samurai_objthr0 | sam2 | 150 | 0.473 | -0.436 | 1.514 | 74 | 66 | 10 | 0.904 |
| mose | samurai_objthr0 | samurai | 150 | -2.957 | -4.993 | -1.312 | 28 | 62 | 60 | 0.000 |
| mose | samurai_objthr0 | oracle_samurai_t01 | 150 | -1.334 | -3.231 | 0.391 | 45 | 56 | 49 | 0.256 |
| mose | samurai_objthr0 | oracle_samurai_t03 | 150 | -1.691 | -3.669 | 0.115 | 48 | 58 | 44 | 0.141 |
| mose | samurai_objthr0 | oracle_samurai_t05 | 150 | -1.817 | -3.856 | 0.024 | 57 | 62 | 31 | 0.202 |
| mose | samurai_objthr0 | oracle_sam2_t01 | 150 | 2.552 | 1.127 | 4.183 | 94 | 48 | 8 | 0.000 |
| mose | samurai_objthr0 | oracle_sam2_t03 | 150 | 2.302 | 0.651 | 4.053 | 96 | 46 | 8 | 0.000 |
| mose | samurai_objthr0 | oracle_sam2_t05 | 150 | 2.688 | 0.812 | 4.734 | 100 | 42 | 8 | 0.000 |
| mose | samurai_objthr0 | oracle_samurai_t05_ptr | 150 | -0.869 | -2.837 | 0.967 | 65 | 54 | 31 | 0.998 |
| mose | samurai_objthr0 | oracle_samurai_objthr0_t05 | 150 | 2.077 | 0.331 | 3.872 | 69 | 27 | 54 | 0.000 |

## Contamination of used spatial memories (non-conditioning)

| model_name | dataset_name | n_uses | share_uses_gt_absent_memory | contam_iou_lt_0.1 | contam_iou_lt_0.3 | contam_iou_lt_0.5 | mean_gt_iou_used |
|---|---|---|---|---|---|---|---|
| sam2 | davis2017 | 22257 | 0.0139 | 0.0131 | 0.0362 | 0.0551 | 0.8708 |
| samurai | davis2017 | 21839 | 0.0025 | 0.0107 | 0.0331 | 0.0515 | 0.8724 |
| samurai_objthr0 | davis2017 | 21839 | 0.0025 | 0.0103 | 0.0327 | 0.0511 | 0.8727 |
| oracle_samurai_t01 | davis2017 | 21813 | 0.0024 | 0.0000 | 0.0224 | 0.0407 | 0.8806 |
| oracle_samurai_t03 | davis2017 | 21367 | 0.0025 | 0.0000 | 0.0000 | 0.0194 | 0.8959 |
| oracle_samurai_t05 | davis2017 | 21329 | 0.0025 | 0.0000 | 0.0000 | 0.0000 | 0.9001 |
| oracle_sam2_t01 | davis2017 | 22242 | 0.0192 | 0.0000 | 0.0251 | 0.0452 | 0.8796 |
| oracle_sam2_t03 | davis2017 | 21918 | 0.0194 | 0.0000 | 0.0000 | 0.0287 | 0.8922 |
| oracle_sam2_t05 | davis2017 | 21656 | 0.0197 | 0.0000 | 0.0000 | 0.0000 | 0.9015 |
| oracle_samurai_t05_ptr | davis2017 | 21330 | 0.0025 | 0.0000 | 0.0000 | 0.0000 | 0.8997 |
| oracle_samurai_objthr0_t05 | davis2017 | 21329 | 0.0025 | 0.0000 | 0.0000 | 0.0000 | 0.9001 |
| sam2 | mose | 133838 | 0.1520 | 0.0915 | 0.1162 | 0.1527 | 0.7471 |
| samurai | mose | 128943 | 0.0774 | 0.0636 | 0.0892 | 0.1239 | 0.7692 |
| samurai_objthr0 | mose | 128520 | 0.0671 | 0.0664 | 0.0923 | 0.1266 | 0.7676 |
| oracle_samurai_t01 | mose | 127050 | 0.0177 | 0.0000 | 0.0364 | 0.0783 | 0.8095 |
| oracle_samurai_t03 | mose | 126541 | 0.0178 | 0.0000 | 0.0000 | 0.0511 | 0.8266 |
| oracle_samurai_t05 | mose | 125507 | 0.0179 | 0.0000 | 0.0000 | 0.0000 | 0.8425 |
| oracle_sam2_t01 | mose | 133259 | 0.1455 | 0.0000 | 0.0424 | 0.0928 | 0.8012 |
| oracle_sam2_t03 | mose | 132704 | 0.1463 | 0.0000 | 0.0000 | 0.0642 | 0.8204 |
| oracle_sam2_t05 | mose | 131664 | 0.1495 | 0.0000 | 0.0000 | 0.0000 | 0.8398 |
| oracle_samurai_t05_ptr | mose | 125363 | 0.0193 | 0.0000 | 0.0000 | 0.0000 | 0.8438 |
| oracle_samurai_objthr0_t05 | mose | 125553 | 0.0236 | 0.0000 | 0.0000 | 0.0000 | 0.8425 |

## Oracle sanity (uses of bad memories must be 0)

| model_name | dataset_name | n_uses | n_uses_of_bad_memory | n_uses_unjudged | share_frames_judged_bad |
|---|---|---|---|---|---|
| oracle_sam2_t01 | davis2017 | 22242 | 0 | 0 | 0.0107 |
| oracle_sam2_t01 | mose | 133259 | 0 | 0 | 0.0756 |
| oracle_sam2_t03 | davis2017 | 21918 | 0 | 0 | 0.0334 |
| oracle_sam2_t03 | mose | 132704 | 0 | 0 | 0.0956 |
| oracle_sam2_t05 | davis2017 | 21656 | 0 | 0 | 0.0535 |
| oracle_sam2_t05 | mose | 131664 | 0 | 0 | 0.1248 |
| oracle_samurai_objthr0_t05 | davis2017 | 21329 | 0 | 0 | 0.0543 |
| oracle_samurai_objthr0_t05 | mose | 125553 | 0 | 0 | 0.1284 |
| oracle_samurai_t01 | davis2017 | 21813 | 0 | 0 | 0.0102 |
| oracle_samurai_t01 | mose | 127050 | 0 | 0 | 0.1048 |
| oracle_samurai_t03 | davis2017 | 21367 | 0 | 0 | 0.0334 |
| oracle_samurai_t03 | mose | 126541 | 0 | 0 | 0.1248 |
| oracle_samurai_t05 | davis2017 | 21329 | 0 | 0 | 0.0543 |
| oracle_samurai_t05 | mose | 125507 | 0 | 0 | 0.1579 |
| oracle_samurai_t05_ptr | davis2017 | 21330 | 0 | 0 | 0.0533 |
| oracle_samurai_t05_ptr | mose | 125363 | 0 | 0 | 0.1493 |
