# Oracle memory selection: oracle_pilot

Videos finished by every model only.

## J&F (mean over objects, %)

| model_name | dataset_name | J | F | JF | n_objects | n_videos |
|---|---|---|---|---|---|---|
| sam2 | davis2017 | 79.83 | 88.71 | 84.27 | 15 | 5 |
| samurai | davis2017 | 76.64 | 85.85 | 81.24 | 15 | 5 |
| samurai_objthr0 | davis2017 | 76.64 | 85.85 | 81.24 | 15 | 5 |
| oracle_samurai_t01 | davis2017 | 80.80 | 90.16 | 85.48 | 15 | 5 |
| oracle_samurai_t03 | davis2017 | 80.82 | 90.19 | 85.50 | 15 | 5 |
| oracle_samurai_t05 | davis2017 | 80.60 | 89.78 | 85.19 | 15 | 5 |
| oracle_sam2_t01 | davis2017 | 80.68 | 90.21 | 85.45 | 15 | 5 |
| oracle_sam2_t03 | davis2017 | 80.73 | 90.21 | 85.47 | 15 | 5 |
| oracle_sam2_t05 | davis2017 | 80.56 | 89.68 | 85.12 | 15 | 5 |
| oracle_samurai_t05_ptr | davis2017 | 80.70 | 90.07 | 85.38 | 15 | 5 |
| oracle_samurai_objthr0_t05 | davis2017 | 80.60 | 89.78 | 85.19 | 15 | 5 |
| sam2 | mose | 66.40 | 71.52 | 68.96 | 18 | 5 |
| samurai | mose | 65.39 | 70.50 | 67.95 | 18 | 5 |
| samurai_objthr0 | mose | 66.05 | 70.85 | 68.45 | 18 | 5 |
| oracle_samurai_t01 | mose | 67.73 | 72.50 | 70.12 | 18 | 5 |
| oracle_samurai_t03 | mose | 69.91 | 74.52 | 72.22 | 18 | 5 |
| oracle_samurai_t05 | mose | 69.48 | 74.23 | 71.85 | 18 | 5 |
| oracle_sam2_t01 | mose | 71.25 | 76.02 | 73.63 | 18 | 5 |
| oracle_sam2_t03 | mose | 72.73 | 77.59 | 75.16 | 18 | 5 |
| oracle_sam2_t05 | mose | 73.09 | 77.24 | 75.17 | 18 | 5 |
| oracle_samurai_t05_ptr | mose | 71.87 | 76.89 | 74.38 | 18 | 5 |
| oracle_samurai_objthr0_t05 | mose | 72.13 | 76.45 | 74.29 | 18 | 5 |

## Video-level paired J&F difference (model - baseline, J&F points)

| dataset_name | baseline | model_name | n_pairs | mean_diff | ci95_lo | ci95_hi | n_b_better | n_a_better | n_tie | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|
| davis2017 | samurai | sam2 | 5 | 1.359 | -3.576 | 7.551 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai | samurai_objthr0 | 5 | 0.000 | 0.000 | 0.000 | 0 | 0 | 5 |  |
| davis2017 | samurai | oracle_samurai_t01 | 5 | 2.544 | -0.000 | 7.632 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai | oracle_samurai_t03 | 5 | 2.556 | -0.000 | 7.669 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai | oracle_samurai_t05 | 5 | 2.263 | -0.789 | 7.577 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai | oracle_sam2_t01 | 5 | 2.510 | -0.243 | 7.672 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai | oracle_sam2_t03 | 5 | 2.526 | -0.243 | 7.719 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai | oracle_sam2_t05 | 5 | 2.207 | -1.039 | 7.558 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai | oracle_samurai_t05_ptr | 5 | 2.397 | -0.651 | 7.843 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai | oracle_samurai_objthr0_t05 | 5 | 2.263 | -0.789 | 7.577 | 1 | 1 | 3 | 1.000 |
| davis2017 | sam2 | samurai | 5 | -1.359 | -7.551 | 3.576 | 1 | 4 | 0 | 0.438 |
| davis2017 | sam2 | samurai_objthr0 | 5 | -1.359 | -7.551 | 3.576 | 1 | 4 | 0 | 0.438 |
| davis2017 | sam2 | oracle_samurai_t01 | 5 | 1.185 | -0.129 | 3.642 | 2 | 3 | 0 | 0.812 |
| davis2017 | sam2 | oracle_samurai_t03 | 5 | 1.198 | -0.129 | 3.654 | 2 | 3 | 0 | 0.812 |
| davis2017 | sam2 | oracle_samurai_t05 | 5 | 0.904 | -0.129 | 2.835 | 2 | 3 | 0 | 1.000 |
| davis2017 | sam2 | oracle_sam2_t01 | 5 | 1.151 | 0.000 | 3.374 | 2 | 0 | 3 | 0.500 |
| davis2017 | sam2 | oracle_sam2_t03 | 5 | 1.167 | 0.000 | 3.390 | 2 | 0 | 3 | 0.500 |
| davis2017 | sam2 | oracle_sam2_t05 | 5 | 0.848 | 0.000 | 2.540 | 2 | 0 | 3 | 0.500 |
| davis2017 | sam2 | oracle_samurai_t05_ptr | 5 | 1.039 | -0.129 | 3.062 | 2 | 3 | 0 | 0.812 |
| davis2017 | sam2 | oracle_samurai_objthr0_t05 | 5 | 0.904 | -0.129 | 2.835 | 2 | 3 | 0 | 1.000 |
| davis2017 | samurai_objthr0 | sam2 | 5 | 1.359 | -3.576 | 7.551 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai_objthr0 | samurai | 5 | 0.000 | 0.000 | 0.000 | 0 | 0 | 5 |  |
| davis2017 | samurai_objthr0 | oracle_samurai_t01 | 5 | 2.544 | -0.000 | 7.632 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai_objthr0 | oracle_samurai_t03 | 5 | 2.556 | -0.000 | 7.669 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai_objthr0 | oracle_samurai_t05 | 5 | 2.263 | -0.789 | 7.577 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai_objthr0 | oracle_sam2_t01 | 5 | 2.510 | -0.243 | 7.672 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai_objthr0 | oracle_sam2_t03 | 5 | 2.526 | -0.243 | 7.719 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai_objthr0 | oracle_sam2_t05 | 5 | 2.207 | -1.039 | 7.558 | 4 | 1 | 0 | 0.438 |
| davis2017 | samurai_objthr0 | oracle_samurai_t05_ptr | 5 | 2.397 | -0.651 | 7.843 | 1 | 1 | 3 | 1.000 |
| davis2017 | samurai_objthr0 | oracle_samurai_objthr0_t05 | 5 | 2.263 | -0.789 | 7.577 | 1 | 1 | 3 | 1.000 |
| mose | samurai | sam2 | 5 | 5.528 | -0.576 | 17.022 | 4 | 1 | 0 | 0.438 |
| mose | samurai | samurai_objthr0 | 5 | 1.744 | -0.009 | 5.222 | 3 | 1 | 1 | 0.375 |
| mose | samurai | oracle_samurai_t01 | 5 | 1.214 | 0.083 | 2.522 | 3 | 0 | 2 | 0.250 |
| mose | samurai | oracle_samurai_t03 | 5 | 2.531 | 0.435 | 4.627 | 3 | 0 | 2 | 0.250 |
| mose | samurai | oracle_samurai_t05 | 5 | 2.332 | 0.435 | 4.229 | 3 | 0 | 2 | 0.250 |
| mose | samurai | oracle_sam2_t01 | 5 | 12.736 | 0.260 | 36.020 | 5 | 0 | 0 | 0.062 |
| mose | samurai | oracle_sam2_t03 | 5 | 13.640 | 0.970 | 36.214 | 5 | 0 | 0 | 0.062 |
| mose | samurai | oracle_sam2_t05 | 5 | 13.640 | 0.962 | 36.222 | 5 | 0 | 0 | 0.062 |
| mose | samurai | oracle_samurai_t05_ptr | 5 | 10.017 | 0.877 | 24.792 | 3 | 0 | 2 | 0.250 |
| mose | samurai | oracle_samurai_objthr0_t05 | 5 | 10.134 | 0.829 | 25.826 | 4 | 0 | 1 | 0.125 |
| mose | sam2 | samurai | 5 | -5.528 | -17.022 | 0.576 | 1 | 4 | 0 | 0.438 |
| mose | sam2 | samurai_objthr0 | 5 | -3.784 | -11.804 | 0.599 | 1 | 4 | 0 | 0.438 |
| mose | sam2 | oracle_samurai_t01 | 5 | -4.314 | -15.654 | 2.698 | 2 | 3 | 0 | 0.812 |
| mose | sam2 | oracle_samurai_t03 | 5 | -2.997 | -14.600 | 4.571 | 2 | 3 | 0 | 1.000 |
| mose | sam2 | oracle_samurai_t05 | 5 | -3.196 | -14.684 | 4.173 | 2 | 3 | 0 | 1.000 |
| mose | sam2 | oracle_sam2_t01 | 5 | 7.208 | 0.093 | 19.288 | 3 | 0 | 2 | 0.250 |
| mose | sam2 | oracle_sam2_t03 | 5 | 8.112 | 0.804 | 19.482 | 3 | 0 | 2 | 0.250 |
| mose | sam2 | oracle_sam2_t05 | 5 | 8.112 | 0.796 | 19.490 | 3 | 0 | 2 | 0.250 |
| mose | sam2 | oracle_samurai_t05_ptr | 5 | 4.489 | 0.971 | 8.006 | 3 | 2 | 0 | 0.312 |
| mose | sam2 | oracle_samurai_objthr0_t05 | 5 | 4.606 | 0.663 | 9.031 | 3 | 2 | 0 | 0.312 |
| mose | samurai_objthr0 | sam2 | 5 | 3.784 | -0.599 | 11.804 | 4 | 1 | 0 | 0.438 |
| mose | samurai_objthr0 | samurai | 5 | -1.744 | -5.222 | 0.009 | 1 | 3 | 1 | 0.375 |
| mose | samurai_objthr0 | oracle_samurai_t01 | 5 | -0.530 | -3.826 | 2.060 | 2 | 2 | 1 | 1.000 |
| mose | samurai_objthr0 | oracle_samurai_t03 | 5 | 0.787 | -3.031 | 4.510 | 2 | 2 | 1 | 1.000 |
| mose | samurai_objthr0 | oracle_samurai_t05 | 5 | 0.588 | -3.093 | 4.037 | 2 | 2 | 1 | 1.000 |
| mose | samurai_objthr0 | oracle_sam2_t01 | 5 | 10.991 | 0.264 | 30.794 | 5 | 0 | 0 | 0.062 |
| mose | samurai_objthr0 | oracle_sam2_t03 | 5 | 11.896 | 0.974 | 30.988 | 5 | 0 | 0 | 0.062 |
| mose | samurai_objthr0 | oracle_sam2_t05 | 5 | 11.896 | 0.966 | 30.995 | 5 | 0 | 0 | 0.062 |
| mose | samurai_objthr0 | oracle_samurai_t05_ptr | 5 | 8.273 | 0.868 | 19.579 | 3 | 1 | 1 | 0.250 |
| mose | samurai_objthr0 | oracle_samurai_objthr0_t05 | 5 | 8.390 | 0.833 | 20.600 | 3 | 0 | 2 | 0.250 |

## Contamination of used spatial memories (non-conditioning)

| model_name | dataset_name | n_uses | share_uses_gt_absent_memory | contam_iou_lt_0.1 | contam_iou_lt_0.3 | contam_iou_lt_0.5 | mean_gt_iou_used |
|---|---|---|---|---|---|---|---|
| sam2 | davis2017 | 4845 | 0.0149 | 0.0421 | 0.0471 | 0.1050 | 0.8197 |
| samurai | davis2017 | 4662 | 0.0026 | 0.0447 | 0.0460 | 0.1002 | 0.8212 |
| samurai_objthr0 | davis2017 | 4662 | 0.0026 | 0.0447 | 0.0460 | 0.1002 | 0.8212 |
| oracle_samurai_t01 | davis2017 | 4636 | 0.0026 | 0.0000 | 0.0013 | 0.0551 | 0.8551 |
| oracle_samurai_t03 | davis2017 | 4632 | 0.0026 | 0.0000 | 0.0000 | 0.0539 | 0.8560 |
| oracle_samurai_t05 | davis2017 | 4596 | 0.0026 | 0.0000 | 0.0000 | 0.0000 | 0.8640 |
| oracle_sam2_t01 | davis2017 | 4830 | 0.0248 | 0.0000 | 0.0113 | 0.0745 | 0.8456 |
| oracle_sam2_t03 | davis2017 | 4807 | 0.0250 | 0.0000 | 0.0000 | 0.0649 | 0.8518 |
| oracle_sam2_t05 | davis2017 | 4703 | 0.0255 | 0.0000 | 0.0000 | 0.0000 | 0.8661 |
| oracle_samurai_t05_ptr | davis2017 | 4597 | 0.0026 | 0.0000 | 0.0000 | 0.0000 | 0.8644 |
| oracle_samurai_objthr0_t05 | davis2017 | 4596 | 0.0026 | 0.0000 | 0.0000 | 0.0000 | 0.8640 |
| sam2 | mose | 8760 | 0.0990 | 0.1680 | 0.2007 | 0.2258 | 0.6973 |
| samurai | mose | 8377 | 0.0554 | 0.1481 | 0.1973 | 0.2171 | 0.7049 |
| samurai_objthr0 | mose | 8377 | 0.0548 | 0.1494 | 0.1977 | 0.2176 | 0.7044 |
| oracle_samurai_t01 | mose | 8153 | 0.0108 | 0.0000 | 0.0931 | 0.1529 | 0.7794 |
| oracle_samurai_t03 | mose | 8142 | 0.0108 | 0.0000 | 0.0000 | 0.0766 | 0.8310 |
| oracle_samurai_t05 | mose | 8057 | 0.0109 | 0.0000 | 0.0000 | 0.0000 | 0.8649 |
| oracle_sam2_t01 | mose | 8730 | 0.1058 | 0.0000 | 0.1050 | 0.1714 | 0.7682 |
| oracle_sam2_t03 | mose | 8670 | 0.1066 | 0.0000 | 0.0000 | 0.0904 | 0.8254 |
| oracle_sam2_t05 | mose | 8488 | 0.1089 | 0.0000 | 0.0000 | 0.0000 | 0.8682 |
| oracle_samurai_t05_ptr | mose | 7946 | 0.0132 | 0.0000 | 0.0000 | 0.0000 | 0.8680 |
| oracle_samurai_objthr0_t05 | mose | 7925 | 0.0146 | 0.0000 | 0.0000 | 0.0000 | 0.8688 |

## Oracle sanity (uses of bad memories must be 0)

| model_name | dataset_name | n_uses | n_uses_of_bad_memory | n_uses_unjudged | share_frames_judged_bad |
|---|---|---|---|---|---|
| oracle_sam2_t01 | davis2017 | 4830 | 0 | 0 | 0.0267 |
| oracle_sam2_t01 | mose | 8730 | 0 | 0 | 0.1399 |
| oracle_sam2_t03 | davis2017 | 4807 | 0 | 0 | 0.0349 |
| oracle_sam2_t03 | mose | 8670 | 0 | 0 | 0.1661 |
| oracle_sam2_t05 | davis2017 | 4703 | 0 | 0 | 0.0977 |
| oracle_sam2_t05 | mose | 8488 | 0 | 0 | 0.1937 |
| oracle_samurai_objthr0_t05 | davis2017 | 4596 | 0 | 0 | 0.0965 |
| oracle_samurai_objthr0_t05 | mose | 7925 | 0 | 0 | 0.1957 |
| oracle_samurai_t01 | davis2017 | 4636 | 0 | 0 | 0.0267 |
| oracle_samurai_t01 | mose | 8153 | 0 | 0 | 0.1661 |
| oracle_samurai_t03 | davis2017 | 4632 | 0 | 0 | 0.0337 |
| oracle_samurai_t03 | mose | 8142 | 0 | 0 | 0.1779 |
| oracle_samurai_t05 | davis2017 | 4596 | 0 | 0 | 0.0965 |
| oracle_samurai_t05 | mose | 8057 | 0 | 0 | 0.2114 |
| oracle_samurai_t05_ptr | davis2017 | 4597 | 0 | 0 | 0.0930 |
| oracle_samurai_t05_ptr | mose | 7946 | 0 | 0 | 0.1930 |
