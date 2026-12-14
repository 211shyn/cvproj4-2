# Feature signal check (Phase 0)

## Frames

| model | dataset | population | n_frames | n_videos | rate_cat | rate_bad | rate_catp | share_cat_gt_absent |
|---|---|---|---|---|---|---|---|---|
| samurai_objthr0 | davis2017 | all | 3843 | 30 | 0.012 | 0.056 | 0.012 | 0.000 |
| samurai_objthr0 | davis2017 | pass | 3773 | 30 | 0.008 | 0.041 | 0.008 | 0.000 |
| samurai_objthr0 | mose | all | 20446 | 149 | 0.114 | 0.175 | 0.073 | 0.390 |
| samurai_objthr0 | mose | pass | 19568 | 147 | 0.097 | 0.145 | 0.061 | 0.399 |
| sam2 | davis2017 | all | 3828 | 30 | 0.004 | 0.046 | 0.004 | 0.000 |
| sam2 | davis2017 | pass | 3760 | 30 | 0.001 | 0.032 | 0.001 | 0.000 |
| sam2 | mose | all | 20332 | 149 | 0.114 | 0.174 | 0.078 | 0.338 |
| sam2 | mose | pass | 19331 | 147 | 0.095 | 0.140 | 0.066 | 0.329 |
| samurai | davis2017 | all | 3851 | 30 | 0.014 | 0.057 | 0.014 | 0.019 |
| samurai | davis2017 | pass | 3776 | 30 | 0.009 | 0.042 | 0.009 | 0.000 |
| samurai | mose | all | 21201 | 150 | 0.139 | 0.200 | 0.077 | 0.485 |
| samurai | mose | pass | 19793 | 147 | 0.105 | 0.153 | 0.059 | 0.462 |

## Detection of `cat` frames

| model | dataset | population | signal | coverage | auroc | auprc | rec_fpr05 | rec_fpr10 |
|---|---|---|---|---|---|---|---|---|
| samurai_objthr0 | davis2017 | all | mask_affinity_score | 1.000 | 0.929 | 0.232 | 0.500 | 0.630 |
| samurai_objthr0 | davis2017 | all | object_score | 1.000 | 0.989 | 0.457 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | motion_score | 0.742 | 0.998 | 0.406 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | anchor_mgap | 0.988 | 0.993 | 0.717 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | proto_mgap | 0.988 | 0.874 | 0.143 | 0.622 | 0.730 |
| samurai_objthr0 | davis2017 | all | prev_mgap | 1.000 | 0.913 | 0.163 | 0.522 | 0.696 |
| samurai_objthr0 | davis2017 | all | zanchor_mgap | 0.938 | 0.464 | 0.009 | 0.059 | 0.059 |
| samurai_objthr0 | davis2017 | all | anchor_gap | 1.000 | 0.778 | 0.036 | 0.261 | 0.413 |
| samurai_objthr0 | davis2017 | all | proto_gap | 1.000 | 0.860 | 0.066 | 0.326 | 0.652 |
| samurai_objthr0 | davis2017 | all | prev_gap | 1.000 | 0.613 | 0.026 | 0.043 | 0.130 |
| samurai_objthr0 | davis2017 | all | zanchor_gap | 0.946 | 0.667 | 0.026 | 0.132 | 0.289 |
| samurai_objthr0 | davis2017 | all | anchor_ptr | 1.000 | 0.197 | 0.007 | 0.000 | 0.000 |
| samurai_objthr0 | davis2017 | all | proto_ptr | 1.000 | 0.711 | 0.029 | 0.174 | 0.304 |
| samurai_objthr0 | davis2017 | all | prev_ptr | 1.000 | 0.629 | 0.018 | 0.043 | 0.152 |
| samurai_objthr0 | davis2017 | all | zanchor_ptr | 0.946 | 0.383 | 0.012 | 0.132 | 0.158 |
| samurai_objthr0 | davis2017 | all | lr_base | 1.000 | 0.989 | 0.405 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | lr_feat | 1.000 | 0.991 | 0.746 | 0.957 | 0.978 |
| samurai_objthr0 | davis2017 | all | lr_obj_anchor | 1.000 | 0.996 | 0.757 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | mask_affinity_score | 1.000 | 0.912 | 0.065 | 0.281 | 0.531 |
| samurai_objthr0 | davis2017 | pass | object_score | 1.000 | 0.989 | 0.340 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | motion_score | 0.748 | 0.998 | 0.456 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | anchor_mgap | 0.992 | 0.994 | 0.769 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | proto_mgap | 0.992 | 0.855 | 0.130 | 0.581 | 0.677 |
| samurai_objthr0 | davis2017 | pass | prev_mgap | 1.000 | 0.886 | 0.074 | 0.406 | 0.562 |
| samurai_objthr0 | davis2017 | pass | zanchor_mgap | 0.945 | 0.483 | 0.007 | 0.036 | 0.036 |
| samurai_objthr0 | davis2017 | pass | anchor_gap | 1.000 | 0.849 | 0.038 | 0.344 | 0.594 |
| samurai_objthr0 | davis2017 | pass | proto_gap | 1.000 | 0.866 | 0.053 | 0.406 | 0.656 |
| samurai_objthr0 | davis2017 | pass | prev_gap | 1.000 | 0.644 | 0.012 | 0.031 | 0.156 |
| samurai_objthr0 | davis2017 | pass | zanchor_gap | 0.951 | 0.634 | 0.020 | 0.138 | 0.241 |
| samurai_objthr0 | davis2017 | pass | anchor_ptr | 1.000 | 0.246 | 0.005 | 0.000 | 0.000 |
| samurai_objthr0 | davis2017 | pass | proto_ptr | 1.000 | 0.628 | 0.013 | 0.094 | 0.188 |
| samurai_objthr0 | davis2017 | pass | prev_ptr | 1.000 | 0.576 | 0.012 | 0.031 | 0.156 |
| samurai_objthr0 | davis2017 | pass | zanchor_ptr | 0.951 | 0.460 | 0.012 | 0.172 | 0.207 |
| samurai_objthr0 | davis2017 | pass | lr_base | 1.000 | 0.989 | 0.327 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | lr_feat | 1.000 | 0.999 | 0.895 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | lr_obj_anchor | 1.000 | 0.999 | 0.813 | 1.000 | 1.000 |
| samurai_objthr0 | mose | all | mask_affinity_score | 1.000 | 0.653 | 0.296 | 0.241 | 0.323 |
| samurai_objthr0 | mose | all | object_score | 1.000 | 0.807 | 0.417 | 0.400 | 0.514 |
| samurai_objthr0 | mose | all | motion_score | 0.654 | 0.551 | 0.127 | 0.106 | 0.168 |
| samurai_objthr0 | mose | all | anchor_mgap | 1.000 | 0.767 | 0.228 | 0.088 | 0.273 |
| samurai_objthr0 | mose | all | proto_mgap | 1.000 | 0.693 | 0.286 | 0.237 | 0.333 |
| samurai_objthr0 | mose | all | prev_mgap | 1.000 | 0.645 | 0.220 | 0.176 | 0.264 |
| samurai_objthr0 | mose | all | zanchor_mgap | 0.940 | 0.447 | 0.112 | 0.071 | 0.114 |
| samurai_objthr0 | mose | all | anchor_gap | 1.000 | 0.614 | 0.157 | 0.091 | 0.155 |
| samurai_objthr0 | mose | all | proto_gap | 1.000 | 0.611 | 0.175 | 0.125 | 0.215 |
| samurai_objthr0 | mose | all | prev_gap | 1.000 | 0.575 | 0.157 | 0.100 | 0.175 |
| samurai_objthr0 | mose | all | zanchor_gap | 0.940 | 0.489 | 0.138 | 0.088 | 0.147 |
| samurai_objthr0 | mose | all | anchor_ptr | 1.000 | 0.414 | 0.096 | 0.039 | 0.080 |
| samurai_objthr0 | mose | all | proto_ptr | 1.000 | 0.521 | 0.117 | 0.045 | 0.104 |
| samurai_objthr0 | mose | all | prev_ptr | 1.000 | 0.474 | 0.104 | 0.040 | 0.081 |
| samurai_objthr0 | mose | all | zanchor_ptr | 0.940 | 0.455 | 0.104 | 0.039 | 0.085 |
| samurai_objthr0 | mose | all | lr_base | 1.000 | 0.806 | 0.414 | 0.394 | 0.517 |
| samurai_objthr0 | mose | all | lr_feat | 1.000 | 0.830 | 0.387 | 0.317 | 0.490 |
| samurai_objthr0 | mose | all | lr_obj_anchor | 1.000 | 0.814 | 0.405 | 0.358 | 0.486 |
| samurai_objthr0 | mose | pass | mask_affinity_score | 1.000 | 0.590 | 0.142 | 0.122 | 0.203 |
| samurai_objthr0 | mose | pass | object_score | 1.000 | 0.781 | 0.335 | 0.336 | 0.451 |
| samurai_objthr0 | mose | pass | motion_score | 0.675 | 0.545 | 0.122 | 0.106 | 0.162 |
| samurai_objthr0 | mose | pass | anchor_mgap | 1.000 | 0.753 | 0.187 | 0.078 | 0.258 |
| samurai_objthr0 | mose | pass | proto_mgap | 1.000 | 0.647 | 0.179 | 0.157 | 0.246 |
| samurai_objthr0 | mose | pass | prev_mgap | 1.000 | 0.605 | 0.157 | 0.131 | 0.214 |
| samurai_objthr0 | mose | pass | zanchor_mgap | 0.945 | 0.405 | 0.084 | 0.038 | 0.073 |
| samurai_objthr0 | mose | pass | anchor_gap | 1.000 | 0.622 | 0.136 | 0.082 | 0.146 |
| samurai_objthr0 | mose | pass | proto_gap | 1.000 | 0.585 | 0.137 | 0.112 | 0.194 |
| samurai_objthr0 | mose | pass | prev_gap | 1.000 | 0.565 | 0.128 | 0.089 | 0.167 |
| samurai_objthr0 | mose | pass | zanchor_gap | 0.945 | 0.459 | 0.104 | 0.073 | 0.117 |
| samurai_objthr0 | mose | pass | anchor_ptr | 1.000 | 0.473 | 0.092 | 0.047 | 0.094 |
| samurai_objthr0 | mose | pass | proto_ptr | 1.000 | 0.488 | 0.089 | 0.012 | 0.064 |
| samurai_objthr0 | mose | pass | prev_ptr | 1.000 | 0.476 | 0.090 | 0.042 | 0.085 |
| samurai_objthr0 | mose | pass | zanchor_ptr | 0.945 | 0.499 | 0.100 | 0.043 | 0.097 |
| samurai_objthr0 | mose | pass | lr_base | 1.000 | 0.782 | 0.350 | 0.334 | 0.450 |
| samurai_objthr0 | mose | pass | lr_feat | 1.000 | 0.814 | 0.316 | 0.269 | 0.433 |
| samurai_objthr0 | mose | pass | lr_obj_anchor | 1.000 | 0.791 | 0.314 | 0.276 | 0.418 |
| sam2 | davis2017 | all | mask_affinity_score | 1.000 | 0.993 | 0.558 | 0.941 | 1.000 |
| sam2 | davis2017 | all | object_score | 1.000 | 0.990 | 0.443 | 1.000 | 1.000 |
| sam2 | davis2017 | all | motion_score | 0.000 |  |  |  |  |
| sam2 | davis2017 | all | anchor_mgap | 0.988 | 0.664 | 0.014 | 0.429 | 0.429 |
| sam2 | davis2017 | all | proto_mgap | 0.988 | 0.926 | 0.197 | 0.429 | 0.571 |
| sam2 | davis2017 | all | prev_mgap | 1.000 | 0.968 | 0.140 | 0.882 | 0.941 |
| sam2 | davis2017 | all | zanchor_mgap | 0.937 | 0.020 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | all | anchor_gap | 1.000 | 0.515 | 0.005 | 0.000 | 0.000 |
| sam2 | davis2017 | all | proto_gap | 1.000 | 0.785 | 0.013 | 0.059 | 0.353 |
| sam2 | davis2017 | all | prev_gap | 1.000 | 0.523 | 0.005 | 0.000 | 0.118 |
| sam2 | davis2017 | all | zanchor_gap | 0.945 | 0.648 | 0.016 | 0.222 | 0.222 |
| sam2 | davis2017 | all | anchor_ptr | 1.000 | 0.121 | 0.003 | 0.000 | 0.000 |
| sam2 | davis2017 | all | proto_ptr | 1.000 | 0.861 | 0.038 | 0.588 | 0.647 |
| sam2 | davis2017 | all | prev_ptr | 1.000 | 0.720 | 0.010 | 0.176 | 0.235 |
| sam2 | davis2017 | all | zanchor_ptr | 0.945 | 0.088 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | all | lr_base | 1.000 | 0.988 | 0.430 | 1.000 | 1.000 |
| sam2 | davis2017 | all | lr_feat | 1.000 | 0.973 | 0.131 | 0.824 | 1.000 |
| sam2 | davis2017 | all | lr_obj_anchor | 1.000 | 0.978 | 0.291 | 0.765 | 1.000 |
| sam2 | davis2017 | pass | mask_affinity_score | 1.000 | 0.983 | 0.057 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | object_score | 1.000 | 0.992 | 0.162 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | motion_score | 0.000 |  |  |  |  |
| sam2 | davis2017 | pass | anchor_mgap | 0.993 | 0.804 | 0.017 | 0.667 | 0.667 |
| sam2 | davis2017 | pass | proto_mgap | 0.993 | 0.971 | 0.281 | 0.667 | 1.000 |
| sam2 | davis2017 | pass | prev_mgap | 1.000 | 0.903 | 0.013 | 0.667 | 0.667 |
| sam2 | davis2017 | pass | zanchor_mgap | 0.945 | 0.018 | 0.000 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | anchor_gap | 1.000 | 0.591 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | proto_gap | 1.000 | 0.905 | 0.005 | 0.000 | 0.667 |
| sam2 | davis2017 | pass | prev_gap | 1.000 | 0.515 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | zanchor_gap | 0.951 | 0.393 | 0.000 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | anchor_ptr | 1.000 | 0.153 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | proto_ptr | 1.000 | 0.749 | 0.010 | 0.667 | 0.667 |
| sam2 | davis2017 | pass | prev_ptr | 1.000 | 0.608 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | zanchor_ptr | 0.951 | 0.362 | 0.000 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | lr_base | 1.000 | 0.992 | 0.179 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | lr_feat | 1.000 | 0.996 | 0.254 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | lr_obj_anchor | 1.000 | 0.984 | 0.168 | 1.000 | 1.000 |
| sam2 | mose | all | mask_affinity_score | 1.000 | 0.666 | 0.310 | 0.264 | 0.350 |
| sam2 | mose | all | object_score | 1.000 | 0.810 | 0.395 | 0.370 | 0.542 |
| sam2 | mose | all | motion_score | 0.000 |  |  |  |  |
| sam2 | mose | all | anchor_mgap | 1.000 | 0.755 | 0.217 | 0.093 | 0.269 |
| sam2 | mose | all | proto_mgap | 1.000 | 0.707 | 0.274 | 0.222 | 0.330 |
| sam2 | mose | all | prev_mgap | 1.000 | 0.651 | 0.207 | 0.149 | 0.242 |
| sam2 | mose | all | zanchor_mgap | 0.939 | 0.451 | 0.114 | 0.071 | 0.112 |
| sam2 | mose | all | anchor_gap | 1.000 | 0.605 | 0.157 | 0.102 | 0.175 |
| sam2 | mose | all | proto_gap | 1.000 | 0.613 | 0.180 | 0.139 | 0.234 |
| sam2 | mose | all | prev_gap | 1.000 | 0.584 | 0.154 | 0.107 | 0.188 |
| sam2 | mose | all | zanchor_gap | 0.939 | 0.477 | 0.133 | 0.084 | 0.140 |
| sam2 | mose | all | anchor_ptr | 1.000 | 0.405 | 0.093 | 0.032 | 0.071 |
| sam2 | mose | all | proto_ptr | 1.000 | 0.536 | 0.118 | 0.038 | 0.092 |
| sam2 | mose | all | prev_ptr | 1.000 | 0.479 | 0.104 | 0.034 | 0.070 |
| sam2 | mose | all | zanchor_ptr | 0.939 | 0.442 | 0.099 | 0.027 | 0.064 |
| sam2 | mose | all | lr_base | 1.000 | 0.801 | 0.387 | 0.367 | 0.539 |
| sam2 | mose | all | lr_feat | 1.000 | 0.819 | 0.393 | 0.327 | 0.481 |
| sam2 | mose | all | lr_obj_anchor | 1.000 | 0.810 | 0.395 | 0.366 | 0.512 |
| sam2 | mose | pass | mask_affinity_score | 1.000 | 0.598 | 0.146 | 0.137 | 0.218 |
| sam2 | mose | pass | object_score | 1.000 | 0.784 | 0.313 | 0.333 | 0.478 |
| sam2 | mose | pass | motion_score | 0.000 |  |  |  |  |
| sam2 | mose | pass | anchor_mgap | 1.000 | 0.740 | 0.174 | 0.082 | 0.248 |
| sam2 | mose | pass | proto_mgap | 1.000 | 0.659 | 0.171 | 0.141 | 0.227 |
| sam2 | mose | pass | prev_mgap | 1.000 | 0.610 | 0.141 | 0.105 | 0.180 |
| sam2 | mose | pass | zanchor_mgap | 0.945 | 0.405 | 0.082 | 0.038 | 0.066 |
| sam2 | mose | pass | anchor_gap | 1.000 | 0.611 | 0.132 | 0.093 | 0.163 |
| sam2 | mose | pass | proto_gap | 1.000 | 0.583 | 0.131 | 0.114 | 0.198 |
| sam2 | mose | pass | prev_gap | 1.000 | 0.568 | 0.120 | 0.089 | 0.167 |
| sam2 | mose | pass | zanchor_gap | 0.945 | 0.455 | 0.099 | 0.067 | 0.112 |
| sam2 | mose | pass | anchor_ptr | 1.000 | 0.469 | 0.087 | 0.040 | 0.087 |
| sam2 | mose | pass | proto_ptr | 1.000 | 0.496 | 0.087 | 0.009 | 0.052 |
| sam2 | mose | pass | prev_ptr | 1.000 | 0.482 | 0.087 | 0.034 | 0.070 |
| sam2 | mose | pass | zanchor_ptr | 0.945 | 0.495 | 0.094 | 0.032 | 0.077 |
| sam2 | mose | pass | lr_base | 1.000 | 0.773 | 0.317 | 0.330 | 0.476 |
| sam2 | mose | pass | lr_feat | 1.000 | 0.799 | 0.311 | 0.275 | 0.432 |
| sam2 | mose | pass | lr_obj_anchor | 1.000 | 0.784 | 0.308 | 0.312 | 0.438 |
| samurai | davis2017 | all | mask_affinity_score | 1.000 | 0.935 | 0.300 | 0.528 | 0.679 |
| samurai | davis2017 | all | object_score | 1.000 | 0.990 | 0.544 | 0.981 | 1.000 |
| samurai | davis2017 | all | motion_score | 0.740 | 0.998 | 0.438 | 1.000 | 1.000 |
| samurai | davis2017 | all | anchor_mgap | 0.988 | 0.992 | 0.706 | 0.977 | 1.000 |
| samurai | davis2017 | all | proto_mgap | 0.988 | 0.891 | 0.215 | 0.636 | 0.773 |
| samurai | davis2017 | all | prev_mgap | 1.000 | 0.917 | 0.183 | 0.509 | 0.717 |
| samurai | davis2017 | all | zanchor_mgap | 0.938 | 0.529 | 0.022 | 0.146 | 0.171 |
| samurai | davis2017 | all | anchor_gap | 1.000 | 0.785 | 0.042 | 0.264 | 0.415 |
| samurai | davis2017 | all | proto_gap | 1.000 | 0.875 | 0.109 | 0.377 | 0.698 |
| samurai | davis2017 | all | prev_gap | 1.000 | 0.608 | 0.057 | 0.075 | 0.151 |
| samurai | davis2017 | all | zanchor_gap | 0.947 | 0.604 | 0.039 | 0.133 | 0.267 |
| samurai | davis2017 | all | anchor_ptr | 1.000 | 0.205 | 0.008 | 0.000 | 0.000 |
| samurai | davis2017 | all | proto_ptr | 1.000 | 0.715 | 0.032 | 0.132 | 0.302 |
| samurai | davis2017 | all | prev_ptr | 1.000 | 0.611 | 0.020 | 0.038 | 0.151 |
| samurai | davis2017 | all | zanchor_ptr | 0.947 | 0.343 | 0.013 | 0.111 | 0.133 |
| samurai | davis2017 | all | lr_base | 1.000 | 0.991 | 0.538 | 1.000 | 1.000 |
| samurai | davis2017 | all | lr_feat | 1.000 | 0.995 | 0.722 | 1.000 | 1.000 |
| samurai | davis2017 | all | lr_obj_anchor | 1.000 | 0.996 | 0.701 | 1.000 | 1.000 |
| samurai | davis2017 | pass | mask_affinity_score | 1.000 | 0.916 | 0.066 | 0.343 | 0.571 |
| samurai | davis2017 | pass | object_score | 1.000 | 0.990 | 0.416 | 1.000 | 1.000 |
| samurai | davis2017 | pass | motion_score | 0.747 | 0.998 | 0.456 | 1.000 | 1.000 |
| samurai | davis2017 | pass | anchor_mgap | 0.992 | 0.992 | 0.730 | 1.000 | 1.000 |
| samurai | davis2017 | pass | proto_mgap | 0.992 | 0.864 | 0.135 | 0.588 | 0.706 |
| samurai | davis2017 | pass | prev_mgap | 1.000 | 0.894 | 0.081 | 0.400 | 0.657 |
| samurai | davis2017 | pass | zanchor_mgap | 0.945 | 0.500 | 0.009 | 0.032 | 0.065 |
| samurai | davis2017 | pass | anchor_gap | 1.000 | 0.838 | 0.038 | 0.314 | 0.543 |
| samurai | davis2017 | pass | proto_gap | 1.000 | 0.873 | 0.057 | 0.400 | 0.686 |
| samurai | davis2017 | pass | prev_gap | 1.000 | 0.627 | 0.013 | 0.029 | 0.143 |
| samurai | davis2017 | pass | zanchor_gap | 0.952 | 0.577 | 0.018 | 0.125 | 0.219 |
| samurai | davis2017 | pass | anchor_ptr | 1.000 | 0.271 | 0.006 | 0.000 | 0.000 |
| samurai | davis2017 | pass | proto_ptr | 1.000 | 0.620 | 0.013 | 0.057 | 0.171 |
| samurai | davis2017 | pass | prev_ptr | 1.000 | 0.591 | 0.013 | 0.029 | 0.143 |
| samurai | davis2017 | pass | zanchor_ptr | 0.952 | 0.438 | 0.013 | 0.156 | 0.188 |
| samurai | davis2017 | pass | lr_base | 1.000 | 0.990 | 0.414 | 1.000 | 1.000 |
| samurai | davis2017 | pass | lr_feat | 1.000 | 0.997 | 0.776 | 1.000 | 1.000 |
| samurai | davis2017 | pass | lr_obj_anchor | 1.000 | 0.997 | 0.645 | 1.000 | 1.000 |
| samurai | mose | all | mask_affinity_score | 1.000 | 0.695 | 0.425 | 0.338 | 0.416 |
| samurai | mose | all | object_score | 1.000 | 0.840 | 0.572 | 0.518 | 0.612 |
| samurai | mose | all | motion_score | 0.635 | 0.566 | 0.130 | 0.106 | 0.171 |
| samurai | mose | all | anchor_mgap | 1.000 | 0.791 | 0.307 | 0.132 | 0.331 |
| samurai | mose | all | proto_mgap | 1.000 | 0.727 | 0.392 | 0.306 | 0.409 |
| samurai | mose | all | prev_mgap | 1.000 | 0.665 | 0.284 | 0.211 | 0.308 |
| samurai | mose | all | zanchor_mgap | 0.940 | 0.478 | 0.158 | 0.088 | 0.144 |
| samurai | mose | all | anchor_gap | 1.000 | 0.681 | 0.279 | 0.207 | 0.272 |
| samurai | mose | all | proto_gap | 1.000 | 0.679 | 0.352 | 0.248 | 0.331 |
| samurai | mose | all | prev_gap | 1.000 | 0.629 | 0.288 | 0.186 | 0.255 |
| samurai | mose | all | zanchor_gap | 0.940 | 0.544 | 0.266 | 0.180 | 0.231 |
| samurai | mose | all | anchor_ptr | 1.000 | 0.360 | 0.102 | 0.021 | 0.041 |
| samurai | mose | all | proto_ptr | 1.000 | 0.541 | 0.152 | 0.053 | 0.122 |
| samurai | mose | all | prev_ptr | 1.000 | 0.439 | 0.118 | 0.034 | 0.065 |
| samurai | mose | all | zanchor_ptr | 0.940 | 0.430 | 0.120 | 0.034 | 0.071 |
| samurai | mose | all | lr_base | 1.000 | 0.835 | 0.553 | 0.516 | 0.615 |
| samurai | mose | all | lr_feat | 1.000 | 0.851 | 0.551 | 0.458 | 0.577 |
| samurai | mose | all | lr_obj_anchor | 1.000 | 0.845 | 0.564 | 0.494 | 0.597 |
| samurai | mose | pass | mask_affinity_score | 1.000 | 0.586 | 0.153 | 0.125 | 0.202 |
| samurai | mose | pass | object_score | 1.000 | 0.794 | 0.407 | 0.402 | 0.493 |
| samurai | mose | pass | motion_score | 0.671 | 0.555 | 0.118 | 0.094 | 0.155 |
| samurai | mose | pass | anchor_mgap | 1.000 | 0.764 | 0.211 | 0.098 | 0.287 |
| samurai | mose | pass | proto_mgap | 1.000 | 0.645 | 0.190 | 0.157 | 0.244 |
| samurai | mose | pass | prev_mgap | 1.000 | 0.595 | 0.156 | 0.120 | 0.203 |
| samurai | mose | pass | zanchor_mgap | 0.946 | 0.406 | 0.090 | 0.040 | 0.071 |
| samurai | mose | pass | anchor_gap | 1.000 | 0.650 | 0.160 | 0.100 | 0.167 |
| samurai | mose | pass | proto_gap | 1.000 | 0.608 | 0.163 | 0.135 | 0.212 |
| samurai | mose | pass | prev_gap | 1.000 | 0.580 | 0.162 | 0.114 | 0.182 |
| samurai | mose | pass | zanchor_gap | 0.946 | 0.458 | 0.114 | 0.072 | 0.114 |
| samurai | mose | pass | anchor_ptr | 1.000 | 0.444 | 0.088 | 0.029 | 0.056 |
| samurai | mose | pass | proto_ptr | 1.000 | 0.471 | 0.093 | 0.009 | 0.054 |
| samurai | mose | pass | prev_ptr | 1.000 | 0.453 | 0.091 | 0.031 | 0.067 |
| samurai | mose | pass | zanchor_ptr | 0.946 | 0.512 | 0.110 | 0.044 | 0.094 |
| samurai | mose | pass | lr_base | 1.000 | 0.787 | 0.396 | 0.399 | 0.491 |
| samurai | mose | pass | lr_feat | 1.000 | 0.815 | 0.383 | 0.340 | 0.471 |
| samurai | mose | pass | lr_obj_anchor | 1.000 | 0.802 | 0.396 | 0.373 | 0.483 |

## Detection of `bad` frames

| model | dataset | population | signal | coverage | auroc | auprc | rec_fpr05 | rec_fpr10 |
|---|---|---|---|---|---|---|---|---|
| samurai_objthr0 | davis2017 | all | mask_affinity_score | 1.000 | 0.980 | 0.746 | 0.883 | 0.953 |
| samurai_objthr0 | davis2017 | all | object_score | 1.000 | 0.955 | 0.555 | 0.776 | 0.888 |
| samurai_objthr0 | davis2017 | all | motion_score | 0.742 | 0.548 | 0.097 | 0.181 | 0.220 |
| samurai_objthr0 | davis2017 | all | anchor_mgap | 0.988 | 0.698 | 0.238 | 0.245 | 0.296 |
| samurai_objthr0 | davis2017 | all | proto_mgap | 0.988 | 0.712 | 0.206 | 0.316 | 0.413 |
| samurai_objthr0 | davis2017 | all | prev_mgap | 1.000 | 0.803 | 0.255 | 0.376 | 0.498 |
| samurai_objthr0 | davis2017 | all | zanchor_mgap | 0.938 | 0.398 | 0.061 | 0.090 | 0.096 |
| samurai_objthr0 | davis2017 | all | anchor_gap | 1.000 | 0.529 | 0.058 | 0.051 | 0.093 |
| samurai_objthr0 | davis2017 | all | proto_gap | 1.000 | 0.580 | 0.070 | 0.079 | 0.168 |
| samurai_objthr0 | davis2017 | all | prev_gap | 1.000 | 0.534 | 0.060 | 0.042 | 0.065 |
| samurai_objthr0 | davis2017 | all | zanchor_gap | 0.946 | 0.509 | 0.051 | 0.038 | 0.087 |
| samurai_objthr0 | davis2017 | all | anchor_ptr | 1.000 | 0.345 | 0.039 | 0.000 | 0.000 |
| samurai_objthr0 | davis2017 | all | proto_ptr | 1.000 | 0.556 | 0.083 | 0.136 | 0.206 |
| samurai_objthr0 | davis2017 | all | prev_ptr | 1.000 | 0.558 | 0.065 | 0.065 | 0.107 |
| samurai_objthr0 | davis2017 | all | zanchor_ptr | 0.946 | 0.505 | 0.059 | 0.098 | 0.136 |
| samurai_objthr0 | davis2017 | all | lr_base | 1.000 | 0.977 | 0.698 | 0.944 | 0.977 |
| samurai_objthr0 | davis2017 | all | lr_feat | 1.000 | 0.965 | 0.734 | 0.897 | 0.958 |
| samurai_objthr0 | davis2017 | all | lr_obj_anchor | 1.000 | 0.940 | 0.512 | 0.673 | 0.827 |
| samurai_objthr0 | davis2017 | pass | mask_affinity_score | 1.000 | 0.975 | 0.637 | 0.845 | 0.935 |
| samurai_objthr0 | davis2017 | pass | object_score | 1.000 | 0.947 | 0.428 | 0.729 | 0.845 |
| samurai_objthr0 | davis2017 | pass | motion_score | 0.748 | 0.578 | 0.108 | 0.221 | 0.269 |
| samurai_objthr0 | davis2017 | pass | anchor_mgap | 0.992 | 0.732 | 0.237 | 0.229 | 0.288 |
| samurai_objthr0 | davis2017 | pass | proto_mgap | 0.992 | 0.698 | 0.139 | 0.275 | 0.405 |
| samurai_objthr0 | davis2017 | pass | prev_mgap | 1.000 | 0.777 | 0.160 | 0.310 | 0.432 |
| samurai_objthr0 | davis2017 | pass | zanchor_mgap | 0.945 | 0.444 | 0.050 | 0.091 | 0.098 |
| samurai_objthr0 | davis2017 | pass | anchor_gap | 1.000 | 0.556 | 0.048 | 0.071 | 0.129 |
| samurai_objthr0 | davis2017 | pass | proto_gap | 1.000 | 0.566 | 0.051 | 0.097 | 0.161 |
| samurai_objthr0 | davis2017 | pass | prev_gap | 1.000 | 0.543 | 0.044 | 0.052 | 0.084 |
| samurai_objthr0 | davis2017 | pass | zanchor_gap | 0.951 | 0.467 | 0.037 | 0.041 | 0.069 |
| samurai_objthr0 | davis2017 | pass | anchor_ptr | 1.000 | 0.369 | 0.030 | 0.000 | 0.000 |
| samurai_objthr0 | davis2017 | pass | proto_ptr | 1.000 | 0.502 | 0.044 | 0.052 | 0.116 |
| samurai_objthr0 | davis2017 | pass | prev_ptr | 1.000 | 0.519 | 0.044 | 0.045 | 0.084 |
| samurai_objthr0 | davis2017 | pass | zanchor_ptr | 0.951 | 0.523 | 0.051 | 0.110 | 0.152 |
| samurai_objthr0 | davis2017 | pass | lr_base | 1.000 | 0.973 | 0.565 | 0.935 | 0.968 |
| samurai_objthr0 | davis2017 | pass | lr_feat | 1.000 | 0.961 | 0.639 | 0.877 | 0.948 |
| samurai_objthr0 | davis2017 | pass | lr_obj_anchor | 1.000 | 0.929 | 0.419 | 0.594 | 0.774 |
| samurai_objthr0 | mose | all | mask_affinity_score | 1.000 | 0.748 | 0.523 | 0.383 | 0.467 |
| samurai_objthr0 | mose | all | object_score | 1.000 | 0.840 | 0.577 | 0.451 | 0.574 |
| samurai_objthr0 | mose | all | motion_score | 0.654 | 0.621 | 0.239 | 0.162 | 0.250 |
| samurai_objthr0 | mose | all | anchor_mgap | 1.000 | 0.765 | 0.323 | 0.090 | 0.262 |
| samurai_objthr0 | mose | all | proto_mgap | 1.000 | 0.736 | 0.419 | 0.272 | 0.380 |
| samurai_objthr0 | mose | all | prev_mgap | 1.000 | 0.693 | 0.357 | 0.222 | 0.326 |
| samurai_objthr0 | mose | all | zanchor_mgap | 0.940 | 0.497 | 0.198 | 0.090 | 0.148 |
| samurai_objthr0 | mose | all | anchor_gap | 1.000 | 0.604 | 0.234 | 0.097 | 0.165 |
| samurai_objthr0 | mose | all | proto_gap | 1.000 | 0.616 | 0.255 | 0.123 | 0.216 |
| samurai_objthr0 | mose | all | prev_gap | 1.000 | 0.584 | 0.228 | 0.093 | 0.166 |
| samurai_objthr0 | mose | all | zanchor_gap | 0.940 | 0.514 | 0.212 | 0.097 | 0.161 |
| samurai_objthr0 | mose | all | anchor_ptr | 1.000 | 0.379 | 0.137 | 0.028 | 0.058 |
| samurai_objthr0 | mose | all | proto_ptr | 1.000 | 0.542 | 0.187 | 0.049 | 0.109 |
| samurai_objthr0 | mose | all | prev_ptr | 1.000 | 0.493 | 0.168 | 0.041 | 0.088 |
| samurai_objthr0 | mose | all | zanchor_ptr | 0.940 | 0.405 | 0.144 | 0.031 | 0.067 |
| samurai_objthr0 | mose | all | lr_base | 1.000 | 0.844 | 0.609 | 0.478 | 0.608 |
| samurai_objthr0 | mose | all | lr_feat | 1.000 | 0.853 | 0.599 | 0.443 | 0.584 |
| samurai_objthr0 | mose | all | lr_obj_anchor | 1.000 | 0.843 | 0.574 | 0.431 | 0.571 |
| samurai_objthr0 | mose | pass | mask_affinity_score | 1.000 | 0.690 | 0.339 | 0.249 | 0.338 |
| samurai_objthr0 | mose | pass | object_score | 1.000 | 0.810 | 0.460 | 0.366 | 0.485 |
| samurai_objthr0 | mose | pass | motion_score | 0.675 | 0.611 | 0.222 | 0.157 | 0.243 |
| samurai_objthr0 | mose | pass | anchor_mgap | 1.000 | 0.749 | 0.262 | 0.080 | 0.238 |
| samurai_objthr0 | mose | pass | proto_mgap | 1.000 | 0.688 | 0.280 | 0.184 | 0.288 |
| samurai_objthr0 | mose | pass | prev_mgap | 1.000 | 0.652 | 0.262 | 0.172 | 0.264 |
| samurai_objthr0 | mose | pass | zanchor_mgap | 0.945 | 0.457 | 0.144 | 0.055 | 0.103 |
| samurai_objthr0 | mose | pass | anchor_gap | 1.000 | 0.609 | 0.194 | 0.082 | 0.147 |
| samurai_objthr0 | mose | pass | proto_gap | 1.000 | 0.593 | 0.200 | 0.111 | 0.193 |
| samurai_objthr0 | mose | pass | prev_gap | 1.000 | 0.577 | 0.185 | 0.085 | 0.161 |
| samurai_objthr0 | mose | pass | zanchor_gap | 0.945 | 0.485 | 0.160 | 0.080 | 0.129 |
| samurai_objthr0 | mose | pass | anchor_ptr | 1.000 | 0.436 | 0.125 | 0.035 | 0.071 |
| samurai_objthr0 | mose | pass | proto_ptr | 1.000 | 0.510 | 0.141 | 0.020 | 0.075 |
| samurai_objthr0 | mose | pass | prev_ptr | 1.000 | 0.495 | 0.141 | 0.044 | 0.096 |
| samurai_objthr0 | mose | pass | zanchor_ptr | 0.945 | 0.456 | 0.134 | 0.037 | 0.080 |
| samurai_objthr0 | mose | pass | lr_base | 1.000 | 0.812 | 0.455 | 0.378 | 0.520 |
| samurai_objthr0 | mose | pass | lr_feat | 1.000 | 0.824 | 0.440 | 0.346 | 0.496 |
| samurai_objthr0 | mose | pass | lr_obj_anchor | 1.000 | 0.814 | 0.454 | 0.344 | 0.483 |
| sam2 | davis2017 | all | mask_affinity_score | 1.000 | 0.985 | 0.719 | 0.960 | 0.994 |
| sam2 | davis2017 | all | object_score | 1.000 | 0.947 | 0.428 | 0.714 | 0.863 |
| sam2 | davis2017 | all | motion_score | 0.000 |  |  |  |  |
| sam2 | davis2017 | all | anchor_mgap | 0.988 | 0.633 | 0.059 | 0.076 | 0.127 |
| sam2 | davis2017 | all | proto_mgap | 0.988 | 0.685 | 0.137 | 0.222 | 0.335 |
| sam2 | davis2017 | all | prev_mgap | 1.000 | 0.794 | 0.210 | 0.339 | 0.489 |
| sam2 | davis2017 | all | zanchor_mgap | 0.937 | 0.381 | 0.059 | 0.100 | 0.114 |
| sam2 | davis2017 | all | anchor_gap | 1.000 | 0.468 | 0.039 | 0.000 | 0.011 |
| sam2 | davis2017 | all | proto_gap | 1.000 | 0.529 | 0.045 | 0.023 | 0.074 |
| sam2 | davis2017 | all | prev_gap | 1.000 | 0.519 | 0.046 | 0.046 | 0.069 |
| sam2 | davis2017 | all | zanchor_gap | 0.945 | 0.475 | 0.039 | 0.027 | 0.041 |
| sam2 | davis2017 | all | anchor_ptr | 1.000 | 0.362 | 0.033 | 0.000 | 0.000 |
| sam2 | davis2017 | all | proto_ptr | 1.000 | 0.560 | 0.074 | 0.166 | 0.206 |
| sam2 | davis2017 | all | prev_ptr | 1.000 | 0.558 | 0.057 | 0.097 | 0.126 |
| sam2 | davis2017 | all | zanchor_ptr | 0.945 | 0.487 | 0.044 | 0.075 | 0.116 |
| sam2 | davis2017 | all | lr_base | 1.000 | 0.971 | 0.595 | 0.943 | 0.971 |
| sam2 | davis2017 | all | lr_feat | 1.000 | 0.956 | 0.592 | 0.903 | 0.943 |
| sam2 | davis2017 | all | lr_obj_anchor | 1.000 | 0.921 | 0.342 | 0.554 | 0.789 |
| sam2 | davis2017 | pass | mask_affinity_score | 1.000 | 0.984 | 0.588 | 0.959 | 0.992 |
| sam2 | davis2017 | pass | object_score | 1.000 | 0.935 | 0.269 | 0.680 | 0.803 |
| sam2 | davis2017 | pass | motion_score | 0.000 |  |  |  |  |
| sam2 | davis2017 | pass | anchor_mgap | 0.993 | 0.663 | 0.049 | 0.049 | 0.098 |
| sam2 | davis2017 | pass | proto_mgap | 0.993 | 0.663 | 0.085 | 0.180 | 0.328 |
| sam2 | davis2017 | pass | prev_mgap | 1.000 | 0.753 | 0.105 | 0.238 | 0.369 |
| sam2 | davis2017 | pass | zanchor_mgap | 0.945 | 0.430 | 0.046 | 0.097 | 0.115 |
| sam2 | davis2017 | pass | anchor_gap | 1.000 | 0.481 | 0.029 | 0.000 | 0.016 |
| sam2 | davis2017 | pass | proto_gap | 1.000 | 0.501 | 0.030 | 0.016 | 0.057 |
| sam2 | davis2017 | pass | prev_gap | 1.000 | 0.516 | 0.033 | 0.057 | 0.074 |
| sam2 | davis2017 | pass | zanchor_gap | 0.951 | 0.421 | 0.025 | 0.009 | 0.009 |
| sam2 | davis2017 | pass | anchor_ptr | 1.000 | 0.396 | 0.024 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | proto_ptr | 1.000 | 0.488 | 0.035 | 0.066 | 0.098 |
| sam2 | davis2017 | pass | prev_ptr | 1.000 | 0.516 | 0.036 | 0.066 | 0.082 |
| sam2 | davis2017 | pass | zanchor_ptr | 0.951 | 0.511 | 0.037 | 0.080 | 0.133 |
| sam2 | davis2017 | pass | lr_base | 1.000 | 0.966 | 0.411 | 0.943 | 0.959 |
| sam2 | davis2017 | pass | lr_feat | 1.000 | 0.952 | 0.408 | 0.885 | 0.926 |
| sam2 | davis2017 | pass | lr_obj_anchor | 1.000 | 0.903 | 0.203 | 0.459 | 0.713 |
| sam2 | mose | all | mask_affinity_score | 1.000 | 0.765 | 0.543 | 0.412 | 0.499 |
| sam2 | mose | all | object_score | 1.000 | 0.843 | 0.561 | 0.451 | 0.589 |
| sam2 | mose | all | motion_score | 0.000 |  |  |  |  |
| sam2 | mose | all | anchor_mgap | 1.000 | 0.757 | 0.312 | 0.083 | 0.247 |
| sam2 | mose | all | proto_mgap | 1.000 | 0.750 | 0.422 | 0.278 | 0.391 |
| sam2 | mose | all | prev_mgap | 1.000 | 0.702 | 0.351 | 0.214 | 0.319 |
| sam2 | mose | all | zanchor_mgap | 0.939 | 0.501 | 0.200 | 0.093 | 0.147 |
| sam2 | mose | all | anchor_gap | 1.000 | 0.595 | 0.232 | 0.104 | 0.175 |
| sam2 | mose | all | proto_gap | 1.000 | 0.615 | 0.261 | 0.139 | 0.226 |
| sam2 | mose | all | prev_gap | 1.000 | 0.589 | 0.223 | 0.096 | 0.174 |
| sam2 | mose | all | zanchor_gap | 0.939 | 0.506 | 0.212 | 0.098 | 0.159 |
| sam2 | mose | all | anchor_ptr | 1.000 | 0.370 | 0.133 | 0.024 | 0.052 |
| sam2 | mose | all | proto_ptr | 1.000 | 0.558 | 0.191 | 0.045 | 0.108 |
| sam2 | mose | all | prev_ptr | 1.000 | 0.498 | 0.167 | 0.038 | 0.082 |
| sam2 | mose | all | zanchor_ptr | 0.939 | 0.396 | 0.139 | 0.024 | 0.057 |
| sam2 | mose | all | lr_base | 1.000 | 0.845 | 0.604 | 0.479 | 0.625 |
| sam2 | mose | all | lr_feat | 1.000 | 0.851 | 0.601 | 0.464 | 0.597 |
| sam2 | mose | all | lr_obj_anchor | 1.000 | 0.842 | 0.562 | 0.445 | 0.584 |
| sam2 | mose | pass | mask_affinity_score | 1.000 | 0.703 | 0.342 | 0.263 | 0.362 |
| sam2 | mose | pass | object_score | 1.000 | 0.810 | 0.435 | 0.364 | 0.492 |
| sam2 | mose | pass | motion_score | 0.000 |  |  |  |  |
| sam2 | mose | pass | anchor_mgap | 1.000 | 0.740 | 0.246 | 0.079 | 0.226 |
| sam2 | mose | pass | proto_mgap | 1.000 | 0.697 | 0.271 | 0.173 | 0.272 |
| sam2 | mose | pass | prev_mgap | 1.000 | 0.658 | 0.247 | 0.160 | 0.247 |
| sam2 | mose | pass | zanchor_mgap | 0.945 | 0.452 | 0.137 | 0.052 | 0.093 |
| sam2 | mose | pass | anchor_gap | 1.000 | 0.598 | 0.183 | 0.083 | 0.150 |
| sam2 | mose | pass | proto_gap | 1.000 | 0.584 | 0.186 | 0.106 | 0.188 |
| sam2 | mose | pass | prev_gap | 1.000 | 0.575 | 0.173 | 0.081 | 0.161 |
| sam2 | mose | pass | zanchor_gap | 0.945 | 0.478 | 0.149 | 0.065 | 0.117 |
| sam2 | mose | pass | anchor_ptr | 1.000 | 0.434 | 0.119 | 0.030 | 0.067 |
| sam2 | mose | pass | proto_ptr | 1.000 | 0.520 | 0.137 | 0.017 | 0.069 |
| sam2 | mose | pass | prev_ptr | 1.000 | 0.504 | 0.137 | 0.038 | 0.087 |
| sam2 | mose | pass | zanchor_ptr | 0.945 | 0.454 | 0.127 | 0.030 | 0.069 |
| sam2 | mose | pass | lr_base | 1.000 | 0.809 | 0.436 | 0.367 | 0.533 |
| sam2 | mose | pass | lr_feat | 1.000 | 0.816 | 0.431 | 0.357 | 0.499 |
| sam2 | mose | pass | lr_obj_anchor | 1.000 | 0.809 | 0.437 | 0.355 | 0.486 |
| samurai | davis2017 | all | mask_affinity_score | 1.000 | 0.980 | 0.746 | 0.887 | 0.955 |
| samurai | davis2017 | all | object_score | 1.000 | 0.957 | 0.577 | 0.783 | 0.891 |
| samurai | davis2017 | all | motion_score | 0.740 | 0.552 | 0.105 | 0.188 | 0.234 |
| samurai | davis2017 | all | anchor_mgap | 0.988 | 0.708 | 0.259 | 0.266 | 0.320 |
| samurai | davis2017 | all | proto_mgap | 0.988 | 0.721 | 0.231 | 0.335 | 0.433 |
| samurai | davis2017 | all | prev_mgap | 1.000 | 0.808 | 0.269 | 0.382 | 0.514 |
| samurai | davis2017 | all | zanchor_mgap | 0.938 | 0.414 | 0.071 | 0.109 | 0.120 |
| samurai | davis2017 | all | anchor_gap | 1.000 | 0.539 | 0.062 | 0.054 | 0.104 |
| samurai | davis2017 | all | proto_gap | 1.000 | 0.592 | 0.084 | 0.100 | 0.195 |
| samurai | davis2017 | all | prev_gap | 1.000 | 0.536 | 0.069 | 0.050 | 0.072 |
| samurai | davis2017 | all | zanchor_gap | 0.947 | 0.500 | 0.055 | 0.042 | 0.089 |
| samurai | davis2017 | all | anchor_ptr | 1.000 | 0.387 | 0.043 | 0.005 | 0.014 |
| samurai | davis2017 | all | proto_ptr | 1.000 | 0.560 | 0.084 | 0.131 | 0.199 |
| samurai | davis2017 | all | prev_ptr | 1.000 | 0.556 | 0.065 | 0.063 | 0.109 |
| samurai | davis2017 | all | zanchor_ptr | 0.947 | 0.505 | 0.064 | 0.105 | 0.141 |
| samurai | davis2017 | all | lr_base | 1.000 | 0.978 | 0.696 | 0.973 | 0.977 |
| samurai | davis2017 | all | lr_feat | 1.000 | 0.968 | 0.730 | 0.941 | 0.955 |
| samurai | davis2017 | all | lr_obj_anchor | 1.000 | 0.937 | 0.513 | 0.552 | 0.810 |
| samurai | davis2017 | pass | mask_affinity_score | 1.000 | 0.975 | 0.637 | 0.848 | 0.937 |
| samurai | davis2017 | pass | object_score | 1.000 | 0.948 | 0.458 | 0.734 | 0.848 |
| samurai | davis2017 | pass | motion_score | 0.747 | 0.579 | 0.109 | 0.221 | 0.279 |
| samurai | davis2017 | pass | anchor_mgap | 0.992 | 0.736 | 0.242 | 0.237 | 0.295 |
| samurai | davis2017 | pass | proto_mgap | 0.992 | 0.703 | 0.144 | 0.282 | 0.417 |
| samurai | davis2017 | pass | prev_mgap | 1.000 | 0.782 | 0.169 | 0.316 | 0.449 |
| samurai | davis2017 | pass | zanchor_mgap | 0.945 | 0.448 | 0.051 | 0.089 | 0.103 |
| samurai | davis2017 | pass | anchor_gap | 1.000 | 0.559 | 0.049 | 0.070 | 0.127 |
| samurai | davis2017 | pass | proto_gap | 1.000 | 0.573 | 0.054 | 0.101 | 0.177 |
| samurai | davis2017 | pass | prev_gap | 1.000 | 0.542 | 0.044 | 0.051 | 0.082 |
| samurai | davis2017 | pass | zanchor_gap | 0.952 | 0.458 | 0.037 | 0.041 | 0.068 |
| samurai | davis2017 | pass | anchor_ptr | 1.000 | 0.418 | 0.033 | 0.006 | 0.019 |
| samurai | davis2017 | pass | proto_ptr | 1.000 | 0.499 | 0.042 | 0.044 | 0.114 |
| samurai | davis2017 | pass | prev_ptr | 1.000 | 0.524 | 0.043 | 0.044 | 0.082 |
| samurai | davis2017 | pass | zanchor_ptr | 0.952 | 0.530 | 0.055 | 0.122 | 0.162 |
| samurai | davis2017 | pass | lr_base | 1.000 | 0.975 | 0.581 | 0.962 | 0.968 |
| samurai | davis2017 | pass | lr_feat | 1.000 | 0.966 | 0.655 | 0.937 | 0.943 |
| samurai | davis2017 | pass | lr_obj_anchor | 1.000 | 0.929 | 0.422 | 0.538 | 0.766 |
| samurai | mose | all | mask_affinity_score | 1.000 | 0.768 | 0.599 | 0.443 | 0.515 |
| samurai | mose | all | object_score | 1.000 | 0.860 | 0.680 | 0.532 | 0.632 |
| samurai | mose | all | motion_score | 0.635 | 0.634 | 0.250 | 0.162 | 0.254 |
| samurai | mose | all | anchor_mgap | 1.000 | 0.785 | 0.395 | 0.125 | 0.316 |
| samurai | mose | all | proto_mgap | 1.000 | 0.758 | 0.511 | 0.332 | 0.438 |
| samurai | mose | all | prev_mgap | 1.000 | 0.703 | 0.414 | 0.253 | 0.357 |
| samurai | mose | all | zanchor_mgap | 0.940 | 0.516 | 0.246 | 0.109 | 0.169 |
| samurai | mose | all | anchor_gap | 1.000 | 0.656 | 0.344 | 0.186 | 0.253 |
| samurai | mose | all | proto_gap | 1.000 | 0.667 | 0.409 | 0.221 | 0.306 |
| samurai | mose | all | prev_gap | 1.000 | 0.625 | 0.348 | 0.165 | 0.231 |
| samurai | mose | all | zanchor_gap | 0.940 | 0.554 | 0.333 | 0.170 | 0.227 |
| samurai | mose | all | anchor_ptr | 1.000 | 0.344 | 0.146 | 0.017 | 0.036 |
| samurai | mose | all | proto_ptr | 1.000 | 0.555 | 0.223 | 0.056 | 0.120 |
| samurai | mose | all | prev_ptr | 1.000 | 0.463 | 0.181 | 0.035 | 0.074 |
| samurai | mose | all | zanchor_ptr | 0.940 | 0.399 | 0.163 | 0.030 | 0.062 |
| samurai | mose | all | lr_base | 1.000 | 0.860 | 0.689 | 0.550 | 0.664 |
| samurai | mose | all | lr_feat | 1.000 | 0.867 | 0.680 | 0.527 | 0.641 |
| samurai | mose | all | lr_obj_anchor | 1.000 | 0.862 | 0.676 | 0.517 | 0.633 |
| samurai | mose | pass | mask_affinity_score | 1.000 | 0.682 | 0.343 | 0.246 | 0.332 |
| samurai | mose | pass | object_score | 1.000 | 0.817 | 0.506 | 0.396 | 0.506 |
| samurai | mose | pass | motion_score | 0.671 | 0.620 | 0.224 | 0.149 | 0.235 |
| samurai | mose | pass | anchor_mgap | 1.000 | 0.758 | 0.284 | 0.096 | 0.263 |
| samurai | mose | pass | proto_mgap | 1.000 | 0.684 | 0.290 | 0.181 | 0.285 |
| samurai | mose | pass | prev_mgap | 1.000 | 0.641 | 0.259 | 0.163 | 0.252 |
| samurai | mose | pass | zanchor_mgap | 0.946 | 0.457 | 0.150 | 0.055 | 0.099 |
| samurai | mose | pass | anchor_gap | 1.000 | 0.629 | 0.216 | 0.092 | 0.159 |
| samurai | mose | pass | proto_gap | 1.000 | 0.609 | 0.222 | 0.125 | 0.206 |
| samurai | mose | pass | prev_gap | 1.000 | 0.586 | 0.215 | 0.103 | 0.171 |
| samurai | mose | pass | zanchor_gap | 0.946 | 0.484 | 0.169 | 0.077 | 0.126 |
| samurai | mose | pass | anchor_ptr | 1.000 | 0.419 | 0.124 | 0.024 | 0.048 |
| samurai | mose | pass | proto_ptr | 1.000 | 0.496 | 0.144 | 0.019 | 0.064 |
| samurai | mose | pass | prev_ptr | 1.000 | 0.476 | 0.141 | 0.035 | 0.081 |
| samurai | mose | pass | zanchor_ptr | 0.946 | 0.472 | 0.145 | 0.039 | 0.081 |
| samurai | mose | pass | lr_base | 1.000 | 0.813 | 0.483 | 0.410 | 0.548 |
| samurai | mose | pass | lr_feat | 1.000 | 0.825 | 0.469 | 0.387 | 0.518 |
| samurai | mose | pass | lr_obj_anchor | 1.000 | 0.819 | 0.501 | 0.384 | 0.507 |

## Detection of `catp` frames

| model | dataset | population | signal | coverage | auroc | auprc | rec_fpr05 | rec_fpr10 |
|---|---|---|---|---|---|---|---|---|
| samurai_objthr0 | davis2017 | all | mask_affinity_score | 1.000 | 0.929 | 0.232 | 0.500 | 0.630 |
| samurai_objthr0 | davis2017 | all | object_score | 1.000 | 0.989 | 0.457 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | motion_score | 0.742 | 0.998 | 0.406 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | anchor_mgap | 0.988 | 0.993 | 0.717 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | proto_mgap | 0.988 | 0.874 | 0.143 | 0.622 | 0.730 |
| samurai_objthr0 | davis2017 | all | prev_mgap | 1.000 | 0.913 | 0.163 | 0.522 | 0.696 |
| samurai_objthr0 | davis2017 | all | zanchor_mgap | 0.938 | 0.464 | 0.009 | 0.059 | 0.059 |
| samurai_objthr0 | davis2017 | all | anchor_gap | 1.000 | 0.778 | 0.036 | 0.261 | 0.413 |
| samurai_objthr0 | davis2017 | all | proto_gap | 1.000 | 0.860 | 0.066 | 0.326 | 0.652 |
| samurai_objthr0 | davis2017 | all | prev_gap | 1.000 | 0.613 | 0.026 | 0.043 | 0.130 |
| samurai_objthr0 | davis2017 | all | zanchor_gap | 0.946 | 0.667 | 0.026 | 0.132 | 0.289 |
| samurai_objthr0 | davis2017 | all | anchor_ptr | 1.000 | 0.197 | 0.007 | 0.000 | 0.000 |
| samurai_objthr0 | davis2017 | all | proto_ptr | 1.000 | 0.711 | 0.029 | 0.174 | 0.304 |
| samurai_objthr0 | davis2017 | all | prev_ptr | 1.000 | 0.629 | 0.018 | 0.043 | 0.152 |
| samurai_objthr0 | davis2017 | all | zanchor_ptr | 0.946 | 0.383 | 0.012 | 0.132 | 0.158 |
| samurai_objthr0 | davis2017 | all | lr_base | 1.000 | 0.989 | 0.405 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | all | lr_feat | 1.000 | 0.991 | 0.746 | 0.957 | 0.978 |
| samurai_objthr0 | davis2017 | all | lr_obj_anchor | 1.000 | 0.996 | 0.757 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | mask_affinity_score | 1.000 | 0.912 | 0.065 | 0.281 | 0.531 |
| samurai_objthr0 | davis2017 | pass | object_score | 1.000 | 0.989 | 0.340 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | motion_score | 0.748 | 0.998 | 0.456 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | anchor_mgap | 0.992 | 0.994 | 0.769 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | proto_mgap | 0.992 | 0.855 | 0.130 | 0.581 | 0.677 |
| samurai_objthr0 | davis2017 | pass | prev_mgap | 1.000 | 0.886 | 0.074 | 0.406 | 0.562 |
| samurai_objthr0 | davis2017 | pass | zanchor_mgap | 0.945 | 0.483 | 0.007 | 0.036 | 0.036 |
| samurai_objthr0 | davis2017 | pass | anchor_gap | 1.000 | 0.849 | 0.038 | 0.344 | 0.594 |
| samurai_objthr0 | davis2017 | pass | proto_gap | 1.000 | 0.866 | 0.053 | 0.406 | 0.656 |
| samurai_objthr0 | davis2017 | pass | prev_gap | 1.000 | 0.644 | 0.012 | 0.031 | 0.156 |
| samurai_objthr0 | davis2017 | pass | zanchor_gap | 0.951 | 0.634 | 0.020 | 0.138 | 0.241 |
| samurai_objthr0 | davis2017 | pass | anchor_ptr | 1.000 | 0.246 | 0.005 | 0.000 | 0.000 |
| samurai_objthr0 | davis2017 | pass | proto_ptr | 1.000 | 0.628 | 0.013 | 0.094 | 0.188 |
| samurai_objthr0 | davis2017 | pass | prev_ptr | 1.000 | 0.576 | 0.012 | 0.031 | 0.156 |
| samurai_objthr0 | davis2017 | pass | zanchor_ptr | 0.951 | 0.460 | 0.012 | 0.172 | 0.207 |
| samurai_objthr0 | davis2017 | pass | lr_base | 1.000 | 0.989 | 0.327 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | lr_feat | 1.000 | 0.999 | 0.895 | 1.000 | 1.000 |
| samurai_objthr0 | davis2017 | pass | lr_obj_anchor | 1.000 | 0.999 | 0.813 | 1.000 | 1.000 |
| samurai_objthr0 | mose | all | mask_affinity_score | 1.000 | 0.678 | 0.236 | 0.242 | 0.315 |
| samurai_objthr0 | mose | all | object_score | 1.000 | 0.771 | 0.249 | 0.329 | 0.459 |
| samurai_objthr0 | mose | all | motion_score | 0.665 | 0.567 | 0.085 | 0.081 | 0.147 |
| samurai_objthr0 | mose | all | anchor_mgap | 1.000 | 0.734 | 0.134 | 0.074 | 0.226 |
| samurai_objthr0 | mose | all | proto_mgap | 1.000 | 0.683 | 0.187 | 0.201 | 0.288 |
| samurai_objthr0 | mose | all | prev_mgap | 1.000 | 0.639 | 0.126 | 0.138 | 0.216 |
| samurai_objthr0 | mose | all | zanchor_mgap | 0.939 | 0.448 | 0.073 | 0.078 | 0.129 |
| samurai_objthr0 | mose | all | anchor_gap | 1.000 | 0.572 | 0.094 | 0.081 | 0.145 |
| samurai_objthr0 | mose | all | proto_gap | 1.000 | 0.557 | 0.092 | 0.091 | 0.175 |
| samurai_objthr0 | mose | all | prev_gap | 1.000 | 0.529 | 0.079 | 0.056 | 0.121 |
| samurai_objthr0 | mose | all | zanchor_gap | 0.939 | 0.495 | 0.087 | 0.086 | 0.141 |
| samurai_objthr0 | mose | all | anchor_ptr | 1.000 | 0.461 | 0.071 | 0.057 | 0.112 |
| samurai_objthr0 | mose | all | proto_ptr | 1.000 | 0.525 | 0.074 | 0.044 | 0.091 |
| samurai_objthr0 | mose | all | prev_ptr | 1.000 | 0.490 | 0.068 | 0.033 | 0.074 |
| samurai_objthr0 | mose | all | zanchor_ptr | 0.939 | 0.479 | 0.071 | 0.045 | 0.104 |
| samurai_objthr0 | mose | all | lr_base | 1.000 | 0.769 | 0.232 | 0.319 | 0.466 |
| samurai_objthr0 | mose | all | lr_feat | 1.000 | 0.801 | 0.226 | 0.242 | 0.419 |
| samurai_objthr0 | mose | all | lr_obj_anchor | 1.000 | 0.775 | 0.238 | 0.283 | 0.415 |
| samurai_objthr0 | mose | pass | mask_affinity_score | 1.000 | 0.616 | 0.088 | 0.108 | 0.177 |
| samurai_objthr0 | mose | pass | object_score | 1.000 | 0.734 | 0.160 | 0.248 | 0.375 |
| samurai_objthr0 | mose | pass | motion_score | 0.682 | 0.561 | 0.080 | 0.082 | 0.142 |
| samurai_objthr0 | mose | pass | anchor_mgap | 1.000 | 0.711 | 0.101 | 0.068 | 0.182 |
| samurai_objthr0 | mose | pass | proto_mgap | 1.000 | 0.632 | 0.094 | 0.103 | 0.178 |
| samurai_objthr0 | mose | pass | prev_mgap | 1.000 | 0.598 | 0.082 | 0.084 | 0.153 |
| samurai_objthr0 | mose | pass | zanchor_mgap | 0.943 | 0.398 | 0.052 | 0.038 | 0.078 |
| samurai_objthr0 | mose | pass | anchor_gap | 1.000 | 0.571 | 0.078 | 0.071 | 0.137 |
| samurai_objthr0 | mose | pass | proto_gap | 1.000 | 0.518 | 0.069 | 0.081 | 0.147 |
| samurai_objthr0 | mose | pass | prev_gap | 1.000 | 0.515 | 0.063 | 0.050 | 0.116 |
| samurai_objthr0 | mose | pass | zanchor_gap | 0.943 | 0.454 | 0.061 | 0.065 | 0.105 |
| samurai_objthr0 | mose | pass | anchor_ptr | 1.000 | 0.538 | 0.070 | 0.069 | 0.135 |
| samurai_objthr0 | mose | pass | proto_ptr | 1.000 | 0.492 | 0.055 | 0.007 | 0.049 |
| samurai_objthr0 | mose | pass | prev_ptr | 1.000 | 0.499 | 0.058 | 0.038 | 0.083 |
| samurai_objthr0 | mose | pass | zanchor_ptr | 0.943 | 0.532 | 0.069 | 0.050 | 0.118 |
| samurai_objthr0 | mose | pass | lr_base | 1.000 | 0.734 | 0.167 | 0.244 | 0.382 |
| samurai_objthr0 | mose | pass | lr_feat | 1.000 | 0.778 | 0.158 | 0.171 | 0.344 |
| samurai_objthr0 | mose | pass | lr_obj_anchor | 1.000 | 0.741 | 0.145 | 0.181 | 0.332 |
| sam2 | davis2017 | all | mask_affinity_score | 1.000 | 0.993 | 0.558 | 0.941 | 1.000 |
| sam2 | davis2017 | all | object_score | 1.000 | 0.990 | 0.443 | 1.000 | 1.000 |
| sam2 | davis2017 | all | motion_score | 0.000 |  |  |  |  |
| sam2 | davis2017 | all | anchor_mgap | 0.988 | 0.664 | 0.014 | 0.429 | 0.429 |
| sam2 | davis2017 | all | proto_mgap | 0.988 | 0.926 | 0.197 | 0.429 | 0.571 |
| sam2 | davis2017 | all | prev_mgap | 1.000 | 0.968 | 0.140 | 0.882 | 0.941 |
| sam2 | davis2017 | all | zanchor_mgap | 0.937 | 0.020 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | all | anchor_gap | 1.000 | 0.515 | 0.005 | 0.000 | 0.000 |
| sam2 | davis2017 | all | proto_gap | 1.000 | 0.785 | 0.013 | 0.059 | 0.353 |
| sam2 | davis2017 | all | prev_gap | 1.000 | 0.523 | 0.005 | 0.000 | 0.118 |
| sam2 | davis2017 | all | zanchor_gap | 0.945 | 0.648 | 0.016 | 0.222 | 0.222 |
| sam2 | davis2017 | all | anchor_ptr | 1.000 | 0.121 | 0.003 | 0.000 | 0.000 |
| sam2 | davis2017 | all | proto_ptr | 1.000 | 0.861 | 0.038 | 0.588 | 0.647 |
| sam2 | davis2017 | all | prev_ptr | 1.000 | 0.720 | 0.010 | 0.176 | 0.235 |
| sam2 | davis2017 | all | zanchor_ptr | 0.945 | 0.088 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | all | lr_base | 1.000 | 0.988 | 0.430 | 1.000 | 1.000 |
| sam2 | davis2017 | all | lr_feat | 1.000 | 0.973 | 0.131 | 0.824 | 1.000 |
| sam2 | davis2017 | all | lr_obj_anchor | 1.000 | 0.978 | 0.291 | 0.765 | 1.000 |
| sam2 | davis2017 | pass | mask_affinity_score | 1.000 | 0.983 | 0.057 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | object_score | 1.000 | 0.992 | 0.162 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | motion_score | 0.000 |  |  |  |  |
| sam2 | davis2017 | pass | anchor_mgap | 0.993 | 0.804 | 0.017 | 0.667 | 0.667 |
| sam2 | davis2017 | pass | proto_mgap | 0.993 | 0.971 | 0.281 | 0.667 | 1.000 |
| sam2 | davis2017 | pass | prev_mgap | 1.000 | 0.903 | 0.013 | 0.667 | 0.667 |
| sam2 | davis2017 | pass | zanchor_mgap | 0.945 | 0.018 | 0.000 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | anchor_gap | 1.000 | 0.591 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | proto_gap | 1.000 | 0.905 | 0.005 | 0.000 | 0.667 |
| sam2 | davis2017 | pass | prev_gap | 1.000 | 0.515 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | zanchor_gap | 0.951 | 0.393 | 0.000 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | anchor_ptr | 1.000 | 0.153 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | proto_ptr | 1.000 | 0.749 | 0.010 | 0.667 | 0.667 |
| sam2 | davis2017 | pass | prev_ptr | 1.000 | 0.608 | 0.001 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | zanchor_ptr | 0.951 | 0.362 | 0.000 | 0.000 | 0.000 |
| sam2 | davis2017 | pass | lr_base | 1.000 | 0.992 | 0.179 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | lr_feat | 1.000 | 0.996 | 0.254 | 1.000 | 1.000 |
| sam2 | davis2017 | pass | lr_obj_anchor | 1.000 | 0.984 | 0.168 | 1.000 | 1.000 |
| sam2 | mose | all | mask_affinity_score | 1.000 | 0.667 | 0.224 | 0.247 | 0.323 |
| sam2 | mose | all | object_score | 1.000 | 0.775 | 0.240 | 0.295 | 0.465 |
| sam2 | mose | all | motion_score | 0.000 |  |  |  |  |
| sam2 | mose | all | anchor_mgap | 1.000 | 0.732 | 0.139 | 0.069 | 0.226 |
| sam2 | mose | all | proto_mgap | 1.000 | 0.672 | 0.174 | 0.173 | 0.268 |
| sam2 | mose | all | prev_mgap | 1.000 | 0.614 | 0.119 | 0.109 | 0.181 |
| sam2 | mose | all | zanchor_mgap | 0.938 | 0.435 | 0.073 | 0.064 | 0.112 |
| sam2 | mose | all | anchor_gap | 1.000 | 0.577 | 0.105 | 0.101 | 0.171 |
| sam2 | mose | all | proto_gap | 1.000 | 0.556 | 0.101 | 0.093 | 0.169 |
| sam2 | mose | all | prev_gap | 1.000 | 0.530 | 0.083 | 0.057 | 0.113 |
| sam2 | mose | all | zanchor_gap | 0.938 | 0.474 | 0.089 | 0.084 | 0.138 |
| sam2 | mose | all | anchor_ptr | 1.000 | 0.445 | 0.070 | 0.043 | 0.093 |
| sam2 | mose | all | proto_ptr | 1.000 | 0.509 | 0.075 | 0.027 | 0.065 |
| sam2 | mose | all | prev_ptr | 1.000 | 0.469 | 0.069 | 0.024 | 0.060 |
| sam2 | mose | all | zanchor_ptr | 0.938 | 0.474 | 0.073 | 0.036 | 0.081 |
| sam2 | mose | all | lr_base | 1.000 | 0.762 | 0.240 | 0.288 | 0.463 |
| sam2 | mose | all | lr_feat | 1.000 | 0.793 | 0.248 | 0.253 | 0.407 |
| sam2 | mose | all | lr_obj_anchor | 1.000 | 0.770 | 0.242 | 0.284 | 0.425 |
| sam2 | mose | pass | mask_affinity_score | 1.000 | 0.606 | 0.098 | 0.118 | 0.183 |
| sam2 | mose | pass | object_score | 1.000 | 0.746 | 0.180 | 0.248 | 0.393 |
| sam2 | mose | pass | motion_score | 0.000 |  |  |  |  |
| sam2 | mose | pass | anchor_mgap | 1.000 | 0.715 | 0.110 | 0.067 | 0.195 |
| sam2 | mose | pass | proto_mgap | 1.000 | 0.622 | 0.098 | 0.094 | 0.166 |
| sam2 | mose | pass | prev_mgap | 1.000 | 0.574 | 0.079 | 0.058 | 0.118 |
| sam2 | mose | pass | zanchor_mgap | 0.943 | 0.389 | 0.054 | 0.038 | 0.068 |
| sam2 | mose | pass | anchor_gap | 1.000 | 0.577 | 0.088 | 0.092 | 0.156 |
| sam2 | mose | pass | proto_gap | 1.000 | 0.519 | 0.073 | 0.073 | 0.134 |
| sam2 | mose | pass | prev_gap | 1.000 | 0.510 | 0.065 | 0.045 | 0.094 |
| sam2 | mose | pass | zanchor_gap | 0.943 | 0.444 | 0.066 | 0.066 | 0.105 |
| sam2 | mose | pass | anchor_ptr | 1.000 | 0.511 | 0.068 | 0.052 | 0.112 |
| sam2 | mose | pass | proto_ptr | 1.000 | 0.471 | 0.057 | 0.006 | 0.035 |
| sam2 | mose | pass | prev_ptr | 1.000 | 0.470 | 0.058 | 0.026 | 0.064 |
| sam2 | mose | pass | zanchor_ptr | 0.943 | 0.530 | 0.071 | 0.042 | 0.096 |
| sam2 | mose | pass | lr_base | 1.000 | 0.730 | 0.187 | 0.247 | 0.388 |
| sam2 | mose | pass | lr_feat | 1.000 | 0.770 | 0.183 | 0.195 | 0.349 |
| sam2 | mose | pass | lr_obj_anchor | 1.000 | 0.740 | 0.176 | 0.225 | 0.348 |
| samurai | davis2017 | all | mask_affinity_score | 1.000 | 0.934 | 0.276 | 0.519 | 0.673 |
| samurai | davis2017 | all | object_score | 1.000 | 0.990 | 0.521 | 0.981 | 1.000 |
| samurai | davis2017 | all | motion_score | 0.740 | 0.998 | 0.406 | 1.000 | 1.000 |
| samurai | davis2017 | all | anchor_mgap | 0.988 | 0.991 | 0.696 | 0.977 | 1.000 |
| samurai | davis2017 | all | proto_mgap | 0.988 | 0.888 | 0.180 | 0.628 | 0.767 |
| samurai | davis2017 | all | prev_mgap | 1.000 | 0.915 | 0.166 | 0.500 | 0.712 |
| samurai | davis2017 | all | zanchor_mgap | 0.938 | 0.517 | 0.015 | 0.125 | 0.150 |
| samurai | davis2017 | all | anchor_gap | 1.000 | 0.781 | 0.040 | 0.250 | 0.404 |
| samurai | davis2017 | all | proto_gap | 1.000 | 0.872 | 0.098 | 0.365 | 0.692 |
| samurai | davis2017 | all | prev_gap | 1.000 | 0.601 | 0.046 | 0.058 | 0.135 |
| samurai | davis2017 | all | zanchor_gap | 0.946 | 0.595 | 0.024 | 0.114 | 0.250 |
| samurai | davis2017 | all | anchor_ptr | 1.000 | 0.209 | 0.008 | 0.000 | 0.000 |
| samurai | davis2017 | all | proto_ptr | 1.000 | 0.711 | 0.031 | 0.135 | 0.288 |
| samurai | davis2017 | all | prev_ptr | 1.000 | 0.605 | 0.019 | 0.038 | 0.135 |
| samurai | davis2017 | all | zanchor_ptr | 0.946 | 0.351 | 0.013 | 0.114 | 0.136 |
| samurai | davis2017 | all | lr_base | 1.000 | 0.990 | 0.514 | 1.000 | 1.000 |
| samurai | davis2017 | all | lr_feat | 1.000 | 0.995 | 0.717 | 1.000 | 1.000 |
| samurai | davis2017 | all | lr_obj_anchor | 1.000 | 0.996 | 0.684 | 1.000 | 1.000 |
| samurai | davis2017 | pass | mask_affinity_score | 1.000 | 0.916 | 0.066 | 0.343 | 0.571 |
| samurai | davis2017 | pass | object_score | 1.000 | 0.990 | 0.416 | 1.000 | 1.000 |
| samurai | davis2017 | pass | motion_score | 0.747 | 0.998 | 0.456 | 1.000 | 1.000 |
| samurai | davis2017 | pass | anchor_mgap | 0.992 | 0.992 | 0.730 | 1.000 | 1.000 |
| samurai | davis2017 | pass | proto_mgap | 0.992 | 0.864 | 0.135 | 0.588 | 0.706 |
| samurai | davis2017 | pass | prev_mgap | 1.000 | 0.894 | 0.081 | 0.400 | 0.657 |
| samurai | davis2017 | pass | zanchor_mgap | 0.945 | 0.500 | 0.009 | 0.032 | 0.065 |
| samurai | davis2017 | pass | anchor_gap | 1.000 | 0.838 | 0.038 | 0.314 | 0.543 |
| samurai | davis2017 | pass | proto_gap | 1.000 | 0.873 | 0.057 | 0.400 | 0.686 |
| samurai | davis2017 | pass | prev_gap | 1.000 | 0.627 | 0.013 | 0.029 | 0.143 |
| samurai | davis2017 | pass | zanchor_gap | 0.952 | 0.577 | 0.018 | 0.125 | 0.219 |
| samurai | davis2017 | pass | anchor_ptr | 1.000 | 0.271 | 0.006 | 0.000 | 0.000 |
| samurai | davis2017 | pass | proto_ptr | 1.000 | 0.620 | 0.013 | 0.057 | 0.171 |
| samurai | davis2017 | pass | prev_ptr | 1.000 | 0.591 | 0.013 | 0.029 | 0.143 |
| samurai | davis2017 | pass | zanchor_ptr | 0.952 | 0.438 | 0.013 | 0.156 | 0.188 |
| samurai | davis2017 | pass | lr_base | 1.000 | 0.990 | 0.414 | 1.000 | 1.000 |
| samurai | davis2017 | pass | lr_feat | 1.000 | 0.997 | 0.776 | 1.000 | 1.000 |
| samurai | davis2017 | pass | lr_obj_anchor | 1.000 | 0.997 | 0.645 | 1.000 | 1.000 |
| samurai | mose | all | mask_affinity_score | 1.000 | 0.697 | 0.276 | 0.307 | 0.376 |
| samurai | mose | all | object_score | 1.000 | 0.778 | 0.304 | 0.378 | 0.491 |
| samurai | mose | all | motion_score | 0.660 | 0.570 | 0.081 | 0.069 | 0.135 |
| samurai | mose | all | anchor_mgap | 1.000 | 0.747 | 0.150 | 0.099 | 0.255 |
| samurai | mose | all | proto_mgap | 1.000 | 0.705 | 0.247 | 0.259 | 0.349 |
| samurai | mose | all | prev_mgap | 1.000 | 0.644 | 0.142 | 0.163 | 0.236 |
| samurai | mose | all | zanchor_mgap | 0.939 | 0.466 | 0.084 | 0.089 | 0.151 |
| samurai | mose | all | anchor_gap | 1.000 | 0.607 | 0.124 | 0.128 | 0.195 |
| samurai | mose | all | proto_gap | 1.000 | 0.592 | 0.149 | 0.145 | 0.222 |
| samurai | mose | all | prev_gap | 1.000 | 0.556 | 0.116 | 0.097 | 0.153 |
| samurai | mose | all | zanchor_gap | 0.939 | 0.511 | 0.126 | 0.127 | 0.179 |
| samurai | mose | all | anchor_ptr | 1.000 | 0.395 | 0.060 | 0.024 | 0.058 |
| samurai | mose | all | proto_ptr | 1.000 | 0.539 | 0.082 | 0.053 | 0.091 |
| samurai | mose | all | prev_ptr | 1.000 | 0.463 | 0.068 | 0.028 | 0.068 |
| samurai | mose | all | zanchor_ptr | 0.939 | 0.469 | 0.073 | 0.044 | 0.100 |
| samurai | mose | all | lr_base | 1.000 | 0.770 | 0.290 | 0.375 | 0.489 |
| samurai | mose | all | lr_feat | 1.000 | 0.795 | 0.297 | 0.318 | 0.445 |
| samurai | mose | all | lr_obj_anchor | 1.000 | 0.782 | 0.302 | 0.367 | 0.465 |
| samurai | mose | pass | mask_affinity_score | 1.000 | 0.607 | 0.088 | 0.110 | 0.177 |
| samurai | mose | pass | object_score | 1.000 | 0.722 | 0.164 | 0.256 | 0.347 |
| samurai | mose | pass | motion_score | 0.684 | 0.560 | 0.075 | 0.062 | 0.123 |
| samurai | mose | pass | anchor_mgap | 1.000 | 0.713 | 0.100 | 0.077 | 0.186 |
| samurai | mose | pass | proto_mgap | 1.000 | 0.630 | 0.097 | 0.119 | 0.187 |
| samurai | mose | pass | prev_mgap | 1.000 | 0.586 | 0.078 | 0.078 | 0.145 |
| samurai | mose | pass | zanchor_mgap | 0.943 | 0.399 | 0.051 | 0.044 | 0.082 |
| samurai | mose | pass | anchor_gap | 1.000 | 0.589 | 0.080 | 0.078 | 0.146 |
| samurai | mose | pass | proto_gap | 1.000 | 0.526 | 0.069 | 0.090 | 0.143 |
| samurai | mose | pass | prev_gap | 1.000 | 0.515 | 0.062 | 0.054 | 0.109 |
| samurai | mose | pass | zanchor_gap | 0.943 | 0.444 | 0.058 | 0.059 | 0.094 |
| samurai | mose | pass | anchor_ptr | 1.000 | 0.478 | 0.054 | 0.031 | 0.075 |
| samurai | mose | pass | proto_ptr | 1.000 | 0.480 | 0.052 | 0.004 | 0.039 |
| samurai | mose | pass | prev_ptr | 1.000 | 0.485 | 0.055 | 0.033 | 0.080 |
| samurai | mose | pass | zanchor_ptr | 0.943 | 0.539 | 0.068 | 0.053 | 0.122 |
| samurai | mose | pass | lr_base | 1.000 | 0.712 | 0.159 | 0.255 | 0.345 |
| samurai | mose | pass | lr_feat | 1.000 | 0.749 | 0.153 | 0.190 | 0.320 |
| samurai | mose | pass | lr_obj_anchor | 1.000 | 0.728 | 0.160 | 0.232 | 0.334 |

## AUROC difference vs predicted IoU (video bootstrap)

| model | dataset | population | label | signal | d_auroc_vs_pred_iou | ci95_lo | ci95_hi |
|---|---|---|---|---|---|---|---|
| samurai_objthr0 | davis2017 | all | cat | anchor_mgap | 0.076 | -0.027 | 0.140 |
| samurai_objthr0 | davis2017 | all | cat | proto_mgap | -0.043 | -0.091 | 0.028 |
| samurai_objthr0 | davis2017 | all | cat | anchor_ptr | -0.732 | -0.980 | -0.636 |
| samurai_objthr0 | davis2017 | all | cat | lr_feat | 0.062 | 0.001 | 0.108 |
| samurai_objthr0 | davis2017 | all | cat | lr_obj_anchor | 0.067 | 0.001 | 0.117 |
| samurai_objthr0 | davis2017 | all | bad | anchor_mgap | -0.281 | -0.433 | -0.007 |
| samurai_objthr0 | davis2017 | all | bad | proto_mgap | -0.267 | -0.442 | -0.055 |
| samurai_objthr0 | davis2017 | all | bad | anchor_ptr | -0.635 | -0.819 | -0.485 |
| samurai_objthr0 | davis2017 | all | bad | lr_feat | -0.015 | -0.059 | 0.009 |
| samurai_objthr0 | davis2017 | all | bad | lr_obj_anchor | -0.040 | -0.114 | 0.004 |
| samurai_objthr0 | davis2017 | all | catp | anchor_mgap | 0.076 | -0.027 | 0.140 |
| samurai_objthr0 | davis2017 | all | catp | proto_mgap | -0.043 | -0.091 | 0.028 |
| samurai_objthr0 | davis2017 | all | catp | anchor_ptr | -0.732 | -0.980 | -0.636 |
| samurai_objthr0 | davis2017 | all | catp | lr_feat | 0.062 | 0.001 | 0.108 |
| samurai_objthr0 | davis2017 | all | catp | lr_obj_anchor | 0.067 | 0.001 | 0.117 |
| samurai_objthr0 | davis2017 | pass | cat | anchor_mgap | 0.082 | -0.033 | 0.147 |
| samurai_objthr0 | davis2017 | pass | cat | proto_mgap | -0.057 | -0.108 | 0.013 |
| samurai_objthr0 | davis2017 | pass | cat | anchor_ptr | -0.666 | -0.979 | -0.545 |
| samurai_objthr0 | davis2017 | pass | cat | lr_feat | 0.087 | 0.002 | 0.148 |
| samurai_objthr0 | davis2017 | pass | cat | lr_obj_anchor | 0.087 | 0.001 | 0.148 |
| samurai_objthr0 | davis2017 | pass | bad | anchor_mgap | -0.244 | -0.355 | 0.003 |
| samurai_objthr0 | davis2017 | pass | bad | proto_mgap | -0.278 | -0.471 | -0.058 |
| samurai_objthr0 | davis2017 | pass | bad | anchor_ptr | -0.607 | -0.768 | -0.494 |
| samurai_objthr0 | davis2017 | pass | bad | lr_feat | -0.014 | -0.062 | 0.016 |
| samurai_objthr0 | davis2017 | pass | bad | lr_obj_anchor | -0.047 | -0.119 | 0.009 |
| samurai_objthr0 | davis2017 | pass | catp | anchor_mgap | 0.082 | -0.033 | 0.147 |
| samurai_objthr0 | davis2017 | pass | catp | proto_mgap | -0.057 | -0.108 | 0.013 |
| samurai_objthr0 | davis2017 | pass | catp | anchor_ptr | -0.666 | -0.979 | -0.545 |
| samurai_objthr0 | davis2017 | pass | catp | lr_feat | 0.087 | 0.002 | 0.148 |
| samurai_objthr0 | davis2017 | pass | catp | lr_obj_anchor | 0.087 | 0.001 | 0.148 |
| samurai_objthr0 | mose | all | cat | anchor_mgap | 0.115 | 0.006 | 0.216 |
| samurai_objthr0 | mose | all | cat | proto_mgap | 0.040 | -0.023 | 0.093 |
| samurai_objthr0 | mose | all | cat | anchor_ptr | -0.238 | -0.415 | -0.115 |
| samurai_objthr0 | mose | all | cat | lr_feat | 0.177 | 0.086 | 0.259 |
| samurai_objthr0 | mose | all | cat | lr_obj_anchor | 0.162 | 0.083 | 0.242 |
| samurai_objthr0 | mose | all | bad | anchor_mgap | 0.017 | -0.076 | 0.098 |
| samurai_objthr0 | mose | all | bad | proto_mgap | -0.012 | -0.066 | 0.038 |
| samurai_objthr0 | mose | all | bad | anchor_ptr | -0.370 | -0.512 | -0.259 |
| samurai_objthr0 | mose | all | bad | lr_feat | 0.105 | 0.043 | 0.169 |
| samurai_objthr0 | mose | all | bad | lr_obj_anchor | 0.095 | 0.036 | 0.161 |
| samurai_objthr0 | mose | all | catp | anchor_mgap | 0.057 | -0.031 | 0.119 |
| samurai_objthr0 | mose | all | catp | proto_mgap | 0.005 | -0.096 | 0.075 |
| samurai_objthr0 | mose | all | catp | anchor_ptr | -0.217 | -0.406 | -0.083 |
| samurai_objthr0 | mose | all | catp | lr_feat | 0.124 | 0.024 | 0.191 |
| samurai_objthr0 | mose | all | catp | lr_obj_anchor | 0.097 | 0.018 | 0.148 |
| samurai_objthr0 | mose | pass | cat | anchor_mgap | 0.163 | 0.059 | 0.275 |
| samurai_objthr0 | mose | pass | cat | proto_mgap | 0.057 | -0.027 | 0.117 |
| samurai_objthr0 | mose | pass | cat | anchor_ptr | -0.117 | -0.266 | -0.023 |
| samurai_objthr0 | mose | pass | cat | lr_feat | 0.224 | 0.133 | 0.308 |
| samurai_objthr0 | mose | pass | cat | lr_obj_anchor | 0.201 | 0.114 | 0.294 |
| samurai_objthr0 | mose | pass | bad | anchor_mgap | 0.059 | -0.034 | 0.161 |
| samurai_objthr0 | mose | pass | bad | proto_mgap | -0.002 | -0.069 | 0.050 |
| samurai_objthr0 | mose | pass | bad | anchor_ptr | -0.254 | -0.368 | -0.156 |
| samurai_objthr0 | mose | pass | bad | lr_feat | 0.134 | 0.068 | 0.198 |
| samurai_objthr0 | mose | pass | bad | lr_obj_anchor | 0.124 | 0.058 | 0.193 |
| samurai_objthr0 | mose | pass | catp | anchor_mgap | 0.095 | -0.006 | 0.166 |
| samurai_objthr0 | mose | pass | catp | proto_mgap | 0.016 | -0.110 | 0.115 |
| samurai_objthr0 | mose | pass | catp | anchor_ptr | -0.078 | -0.231 | 0.012 |
| samurai_objthr0 | mose | pass | catp | lr_feat | 0.162 | 0.040 | 0.256 |
| samurai_objthr0 | mose | pass | catp | lr_obj_anchor | 0.125 | 0.014 | 0.207 |
| sam2 | davis2017 | all | cat | anchor_mgap | -0.323 | -0.628 | 0.001 |
| sam2 | davis2017 | all | cat | proto_mgap | -0.060 | -0.144 | 0.020 |
| sam2 | davis2017 | all | cat | anchor_ptr | -0.872 | -0.941 | -0.692 |
| sam2 | davis2017 | all | cat | lr_feat | -0.020 | -0.033 | -0.008 |
| sam2 | davis2017 | all | cat | lr_obj_anchor | -0.015 | -0.072 | -0.001 |
| sam2 | davis2017 | all | bad | anchor_mgap | -0.352 | -0.443 | -0.040 |
| sam2 | davis2017 | all | bad | proto_mgap | -0.300 | -0.496 | -0.029 |
| sam2 | davis2017 | all | bad | anchor_ptr | -0.623 | -0.848 | -0.489 |
| sam2 | davis2017 | all | bad | lr_feat | -0.029 | -0.059 | -0.013 |
| sam2 | davis2017 | all | bad | lr_obj_anchor | -0.065 | -0.139 | -0.016 |
| sam2 | davis2017 | all | catp | anchor_mgap | -0.323 | -0.628 | 0.001 |
| sam2 | davis2017 | all | catp | proto_mgap | -0.060 | -0.144 | 0.020 |
| sam2 | davis2017 | all | catp | anchor_ptr | -0.872 | -0.941 | -0.692 |
| sam2 | davis2017 | all | catp | lr_feat | -0.020 | -0.033 | -0.008 |
| sam2 | davis2017 | all | catp | lr_obj_anchor | -0.015 | -0.072 | -0.001 |
| sam2 | davis2017 | pass | cat | anchor_mgap | -0.179 | -0.614 | 0.005 |
| sam2 | davis2017 | pass | cat | proto_mgap | -0.012 | -0.103 | 0.024 |
| sam2 | davis2017 | pass | cat | anchor_ptr | -0.829 | -0.979 | -0.521 |
| sam2 | davis2017 | pass | cat | lr_feat | 0.013 | -0.009 | 0.026 |
| sam2 | davis2017 | pass | cat | lr_obj_anchor | 0.001 | -0.048 | 0.024 |
| sam2 | davis2017 | pass | bad | anchor_mgap | -0.321 | -0.401 | -0.036 |
| sam2 | davis2017 | pass | bad | proto_mgap | -0.321 | -0.532 | -0.043 |
| sam2 | davis2017 | pass | bad | anchor_ptr | -0.587 | -0.781 | -0.471 |
| sam2 | davis2017 | pass | bad | lr_feat | -0.032 | -0.073 | -0.016 |
| sam2 | davis2017 | pass | bad | lr_obj_anchor | -0.081 | -0.161 | -0.022 |
| sam2 | davis2017 | pass | catp | anchor_mgap | -0.179 | -0.614 | 0.005 |
| sam2 | davis2017 | pass | catp | proto_mgap | -0.012 | -0.103 | 0.024 |
| sam2 | davis2017 | pass | catp | anchor_ptr | -0.829 | -0.979 | -0.521 |
| sam2 | davis2017 | pass | catp | lr_feat | 0.013 | -0.009 | 0.026 |
| sam2 | davis2017 | pass | catp | lr_obj_anchor | 0.001 | -0.048 | 0.024 |
| sam2 | mose | all | cat | anchor_mgap | 0.090 | 0.013 | 0.158 |
| sam2 | mose | all | cat | proto_mgap | 0.042 | -0.023 | 0.098 |
| sam2 | mose | all | cat | anchor_ptr | -0.261 | -0.416 | -0.149 |
| sam2 | mose | all | cat | lr_feat | 0.153 | 0.089 | 0.206 |
| sam2 | mose | all | cat | lr_obj_anchor | 0.144 | 0.084 | 0.202 |
| sam2 | mose | all | bad | anchor_mgap | -0.009 | -0.080 | 0.052 |
| sam2 | mose | all | bad | proto_mgap | -0.015 | -0.068 | 0.035 |
| sam2 | mose | all | bad | anchor_ptr | -0.396 | -0.511 | -0.297 |
| sam2 | mose | all | bad | lr_feat | 0.085 | 0.041 | 0.127 |
| sam2 | mose | all | bad | lr_obj_anchor | 0.076 | 0.030 | 0.118 |
| sam2 | mose | all | catp | anchor_mgap | 0.064 | -0.033 | 0.142 |
| sam2 | mose | all | catp | proto_mgap | 0.005 | -0.087 | 0.073 |
| sam2 | mose | all | catp | anchor_ptr | -0.222 | -0.386 | -0.091 |
| sam2 | mose | all | catp | lr_feat | 0.126 | 0.026 | 0.190 |
| sam2 | mose | all | catp | lr_obj_anchor | 0.103 | 0.024 | 0.154 |
| sam2 | mose | pass | cat | anchor_mgap | 0.143 | 0.061 | 0.210 |
| sam2 | mose | pass | cat | proto_mgap | 0.062 | -0.024 | 0.132 |
| sam2 | mose | pass | cat | anchor_ptr | -0.129 | -0.253 | -0.033 |
| sam2 | mose | pass | cat | lr_feat | 0.202 | 0.125 | 0.267 |
| sam2 | mose | pass | cat | lr_obj_anchor | 0.186 | 0.113 | 0.259 |
| sam2 | mose | pass | bad | anchor_mgap | 0.037 | -0.037 | 0.095 |
| sam2 | mose | pass | bad | proto_mgap | -0.006 | -0.077 | 0.049 |
| sam2 | mose | pass | bad | anchor_ptr | -0.269 | -0.370 | -0.182 |
| sam2 | mose | pass | bad | lr_feat | 0.113 | 0.060 | 0.159 |
| sam2 | mose | pass | bad | lr_obj_anchor | 0.106 | 0.050 | 0.158 |
| sam2 | mose | pass | catp | anchor_mgap | 0.110 | -0.000 | 0.188 |
| sam2 | mose | pass | catp | proto_mgap | 0.016 | -0.109 | 0.099 |
| sam2 | mose | pass | catp | anchor_ptr | -0.095 | -0.236 | -0.007 |
| sam2 | mose | pass | catp | lr_feat | 0.164 | 0.048 | 0.255 |
| sam2 | mose | pass | catp | lr_obj_anchor | 0.134 | 0.030 | 0.215 |
| samurai | davis2017 | all | cat | anchor_mgap | 0.065 | -0.015 | 0.133 |
| samurai | davis2017 | all | cat | proto_mgap | -0.036 | -0.085 | 0.021 |
| samurai | davis2017 | all | cat | anchor_ptr | -0.730 | -0.959 | -0.606 |
| samurai | davis2017 | all | cat | lr_feat | 0.060 | 0.005 | 0.110 |
| samurai | davis2017 | all | cat | lr_obj_anchor | 0.061 | 0.004 | 0.113 |
| samurai | davis2017 | all | bad | anchor_mgap | -0.271 | -0.422 | -0.008 |
| samurai | davis2017 | all | bad | proto_mgap | -0.258 | -0.432 | -0.048 |
| samurai | davis2017 | all | bad | anchor_ptr | -0.593 | -0.828 | -0.415 |
| samurai | davis2017 | all | bad | lr_feat | -0.012 | -0.041 | 0.011 |
| samurai | davis2017 | all | bad | lr_obj_anchor | -0.042 | -0.099 | 0.005 |
| samurai | davis2017 | all | catp | anchor_mgap | 0.066 | -0.016 | 0.133 |
| samurai | davis2017 | all | catp | proto_mgap | -0.036 | -0.086 | 0.023 |
| samurai | davis2017 | all | catp | anchor_ptr | -0.725 | -0.957 | -0.605 |
| samurai | davis2017 | all | catp | lr_feat | 0.061 | 0.006 | 0.111 |
| samurai | davis2017 | all | catp | lr_obj_anchor | 0.062 | 0.005 | 0.113 |
| samurai | davis2017 | pass | cat | anchor_mgap | 0.075 | -0.025 | 0.143 |
| samurai | davis2017 | pass | cat | proto_mgap | -0.053 | -0.104 | 0.014 |
| samurai | davis2017 | pass | cat | anchor_ptr | -0.645 | -0.942 | -0.510 |
| samurai | davis2017 | pass | cat | lr_feat | 0.081 | 0.009 | 0.144 |
| samurai | davis2017 | pass | cat | lr_obj_anchor | 0.081 | 0.008 | 0.144 |
| samurai | davis2017 | pass | bad | anchor_mgap | -0.240 | -0.354 | 0.000 |
| samurai | davis2017 | pass | bad | proto_mgap | -0.273 | -0.464 | -0.057 |
| samurai | davis2017 | pass | bad | anchor_ptr | -0.557 | -0.785 | -0.423 |
| samurai | davis2017 | pass | bad | lr_feat | -0.009 | -0.044 | 0.017 |
| samurai | davis2017 | pass | bad | lr_obj_anchor | -0.047 | -0.107 | 0.010 |
| samurai | davis2017 | pass | catp | anchor_mgap | 0.075 | -0.025 | 0.143 |
| samurai | davis2017 | pass | catp | proto_mgap | -0.053 | -0.104 | 0.014 |
| samurai | davis2017 | pass | catp | anchor_ptr | -0.645 | -0.942 | -0.510 |
| samurai | davis2017 | pass | catp | lr_feat | 0.081 | 0.009 | 0.144 |
| samurai | davis2017 | pass | catp | lr_obj_anchor | 0.081 | 0.008 | 0.144 |
| samurai | mose | all | cat | anchor_mgap | 0.096 | 0.016 | 0.182 |
| samurai | mose | all | cat | proto_mgap | 0.033 | -0.029 | 0.081 |
| samurai | mose | all | cat | anchor_ptr | -0.335 | -0.458 | -0.227 |
| samurai | mose | all | cat | lr_feat | 0.156 | 0.088 | 0.223 |
| samurai | mose | all | cat | lr_obj_anchor | 0.150 | 0.088 | 0.215 |
| samurai | mose | all | bad | anchor_mgap | 0.017 | -0.058 | 0.100 |
| samurai | mose | all | bad | proto_mgap | -0.009 | -0.056 | 0.033 |
| samurai | mose | all | bad | anchor_ptr | -0.424 | -0.522 | -0.330 |
| samurai | mose | all | bad | lr_feat | 0.099 | 0.052 | 0.153 |
| samurai | mose | all | bad | lr_obj_anchor | 0.094 | 0.042 | 0.153 |
| samurai | mose | all | catp | anchor_mgap | 0.050 | -0.038 | 0.109 |
| samurai | mose | all | catp | proto_mgap | 0.008 | -0.071 | 0.074 |
| samurai | mose | all | catp | anchor_ptr | -0.302 | -0.464 | -0.193 |
| samurai | mose | all | catp | lr_feat | 0.098 | 0.032 | 0.147 |
| samurai | mose | all | catp | lr_obj_anchor | 0.086 | 0.019 | 0.135 |
| samurai | mose | pass | cat | anchor_mgap | 0.178 | 0.087 | 0.277 |
| samurai | mose | pass | cat | proto_mgap | 0.059 | -0.019 | 0.118 |
| samurai | mose | pass | cat | anchor_ptr | -0.141 | -0.261 | -0.045 |
| samurai | mose | pass | cat | lr_feat | 0.229 | 0.151 | 0.311 |
| samurai | mose | pass | cat | lr_obj_anchor | 0.216 | 0.138 | 0.301 |
| samurai | mose | pass | bad | anchor_mgap | 0.076 | -0.014 | 0.170 |
| samurai | mose | pass | bad | proto_mgap | 0.002 | -0.061 | 0.055 |
| samurai | mose | pass | bad | anchor_ptr | -0.263 | -0.361 | -0.173 |
| samurai | mose | pass | bad | lr_feat | 0.143 | 0.088 | 0.206 |
| samurai | mose | pass | bad | lr_obj_anchor | 0.137 | 0.076 | 0.206 |
| samurai | mose | pass | catp | anchor_mgap | 0.105 | -0.003 | 0.180 |
| samurai | mose | pass | catp | proto_mgap | 0.023 | -0.100 | 0.117 |
| samurai | mose | pass | catp | anchor_ptr | -0.129 | -0.224 | -0.046 |
| samurai | mose | pass | catp | lr_feat | 0.142 | 0.046 | 0.220 |
| samurai | mose | pass | catp | lr_obj_anchor | 0.121 | 0.014 | 0.200 |
