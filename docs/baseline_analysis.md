# SAMURAI baseline analysis (before the motion-model changes)

Scope: the code of this repository at commit `906a1e9` (branch `SAMURAI_BM`; SAMURAI sources equal
`76ba195` on `master`), read from the sources. Line numbers refer to that commit unless marked
"(new)". A longer review of the fork vs. upstream SAM 2.1 already exists in
[`experiment/docs/CODE_ANALYSIS.md`](../experiment/docs/CODE_ANALYSIS.md); this file focuses on what
the motion-model work depends on.

Files read: `sam2/sam2/utils/kalman_filter.py`, `sam2/sam2/modeling/sam2_base.py`,
`sam2/sam2/sam2_video_predictor.py`, `sam2/sam2/configs/samurai/*.yaml`, `sam2/sam2/build_sam.py`,
`scripts/main_inference.py`, `scripts/main_inference_chunk.py`, `lib/test/evaluation/`, `README.md`,
and the existing evaluation harness `experiment/` (sambench).

## 1. Kalman filter: initialisation, prediction, update

`KalmanFilter` (`utils/kalman_filter.py`) is the SORT/DeepSORT constant-velocity filter.

| step | code | maths |
|---|---|---|
| `initiate(z)` | l.54 | mean = `[z, 0, 0, 0, 0]`; P = diag(std^2) with std = `[2wp h, 2wp h, 1e-2, 2wp h, 10wv h, 10wv h, 1e-5, 10wv h]` (h = z[3]) |
| `predict(m, P)` | l.87 | Q = diag(`[wp h, wp h, 1e-2, wp h, wv h, wv h, 1e-5, wv h]`^2) with h = m[3] **before** the transition; m' = F m; P' = F P F^T + Q |
| `project(m, P)` | l.125 | R = diag(`[wp h, wp h, 1e-1, wp h]`^2); returns H m, H P H^T + R |
| `update(m, P, z)` | l.193 | Cholesky of S = H P H^T + R; K = P H^T S^-1 (`cho_solve`); m + K (z - H m); P - K S K^T |
| `multi_predict` | l.154 | vectorised `predict` |
| `gating_distance` | l.227 | squared Mahalanobis distance in measurement space (unused by SAMURAI) |

wp = `_std_weight_position` = 1/20, wv = `_std_weight_velocity` = 1/160, dt = 1 (one frame).
The noise is **height-proportional** for x, y, h and constant for the aspect ratio a.

## 2. State vector and matrices

* state (8): `[x, y, a, h, vx, vy, va, vh]` -- **xyah**: centre x, centre y, aspect ratio a = w / h, height h.
  The paper text speaks of x, y, w, h; the code uses xyah and this work keeps it.
* F (8x8) = `[[I4, dt I4], [0, I4]]`, H (4x8) = `[I4, 0]`; P, Q 8x8; R 4x4 (all diagonal except P after updates).
* Coordinates are in the model's **1024x1024 input space** (masks are produced at `image_size` = 1024
  before being resized back to the frame), not in original-frame pixels.

## 3. Box conversion

* mask -> box: `torch.argwhere(mask > 0)` min/max -> `[x_min, y_min, x_max, y_max]` (no +1), `[0,0,0,0]`
  for an empty mask (`sam2_base.py` l.426-432, 444-450, 463-470).
* `xyxy_to_xyah` (l.308): h = y2 - y1 (**replaced by 1 when h == 0**), a = w / h. An empty mask therefore
  becomes `[0, 0, 0, 1]` (a = 0), which is a valid-looking measurement for the original filter.
* `xyah_to_xyxy` (l.318): inverse; no clamping (a negative h would give an inverted box).

## 4. KF-IoU

`compute_iou(kf_mean[:4], candidate_boxes)` (l.271): the predicted xyah state (first four entries) is
converted to xyxy and compared with each candidate box; a `[0,0,0,0]` candidate gets IoU 0. Only the first
4 state entries are used, so a larger state (CA) needs no change here.

## 5. Combining motion score and mask affinity (mask selection)

In `_forward_sam_heads` (`sam2_base.py` l.419-498), only when `multimask_output and samurai_mode`:

| branch | condition | mask choice | KF action |
|---|---|---|---|
| init | `kf_mean is None` or `stable_frames == 0` | argmax affinity | `initiate` from the chosen box, `stable_frames += 1` |
| warm-up | `stable_frames < stable_frames_threshold` (15) | argmax affinity | `predict`; `update` if affinity > `stable_ious_threshold` (0.3) and `stable_frames += 1`, else `stable_frames = 0` |
| KF-weighted | otherwise | argmax of `kf_score_weight * kf_ious + (1 - kf_score_weight) * ious` | `predict`; if chosen affinity < 0.3: `stable_frames = 0`, else `update` with the chosen box |

`kf_score_weight` = **0.25** for Tiny / Small / Base+ and **0.15** for Large (configs); the Python default is 0.15.
The motion prior influences selection only after 15 stable frames, and an unreliable choice resets the KF
(re-initialisation next frame).

## 6. Stable frames and KF (re)initialisation

`stable_frames` counts consecutive accepted updates. It is reset to 0 whenever the selected mask's
affinity is below 0.3; the next frame then re-initialises the KF from the argmax mask (velocity reset to 0).
`stable_frames_threshold` = 15, `stable_ious_threshold` = 0.3 in all configs.

## 7. Types and ranges of the scores

* `ious` (mask affinity): tensor [B, 3] (fp16/fp32 under autocast); `iou_prediction_use_sigmoid: True`
  in the configs, so values are in (0, 1) (observed 0.07-0.94 on airplane-1).
* `object_score_logits`: tensor [B, 1], an **unbounded logit** (observed 3.7-21.4 on airplane-1; negative
  when the object is absent). The object is treated as present when the logit > `min_obj_score_logits` (= -1
  in this fork, 0 upstream).
* `kf_ious`: `torch.tensor` of 3 Python floats in [0, 1]; only exists in the KF-weighted branch.

## 8. Motion score -> memory selection, key consistency

* `_forward_sam_heads` returns `ious[0][best]` and `kf_ious[best]` (or `None`); `track_step` stores them as
  `current_out["best_iou_score"]` and `current_out["kf_ious"]` (l.1012-1013).
* `SAM2VideoPredictor._run_single_frame_inference` copies them into the compact per-frame output as
  **`"best_iou_score"`** and **`"kf_score"`** (`sam2_video_predictor.py` l.970-980).
* `_prepare_memory_conditioned_features` (l.663-687) reads `best_iou_score`, `object_score_logits` and
  `kf_score` from `output_dict["non_cond_frame_outputs"]` -- the predictor's compact outputs -- and keeps
  frame i if affinity > 0.5, object logit > 0.0 and (`kf_score` is None or > 0.0).

**Conclusion:** the name difference `kf_ious` (model) vs `kf_score` (memory selection) is bridged by the
predictor; the KF score does reach memory selection in the video-predictor path. No change was made.
(It would *not* be bridged if `track_step` outputs were fed to memory selection directly without the
predictor; nothing in this repository does that.) Consequence worth knowing: frames whose selected mask
has KF-IoU 0 are excluded from the memory bank; init / warm-up frames have `kf_score = None` and pass.

## 9. Per-video state

KF mean/covariance, `stable_frames`, `frame_cnt` and `history` are attributes of the **model**
(`sam2_base.py` l.202-209), not of the per-video `inference_state`; `reset_state()` does not clear them.
The official `main_inference.py` / `main_inference_chunk.py` rebuild the predictor for every video, so each
video starts fresh. `experiment/` reuses one model and resets these attributes explicitly
(`sambench/inference/runner.py:reset_model_state`). (new) `SAM2Base.reset_motion_state()` does the same and
also clears the adaptive filter state; `runner.reset_model_state` now calls `kf.reset()` as well.

## 10. Running and evaluating the baseline

* Official: `python scripts/main_inference.py` (hard-coded LaSOT, Base+, writes
  `results/samurai/samurai_base_plus/<seq>.txt`), `scripts/main_inference_chunk.py` (LaSOT-ext,
  multi-process). `lib/test/evaluation/` is the pytracking-style toolkit (dataset classes, `Tracker`
  result loading) used for the paper's numbers.
* This project: `experiment/run_baseline.py` (sambench) -- same model build, one predictor per model,
  explicit state reset, pytracking-style LaSOT OPE metrics (Success AUC, Precision@20px, Normalized
  Precision), FPS, failure isolation, `--debug` per-frame logs of SAMURAI internals.
* Existing results reused here: `experiment/results/full_tiny` -- SAM 2.1 (`sam2_tiny`) and SAMURAI
  (`samurai_tiny`) on all 280 LaSOT test sequences, Hiera-Tiny, FP16, with `--debug` logs
  (code `76ba195`; SAMURAI AUC 70.55).

## Baseline issues noticed (documented, baseline left unchanged)

1. An empty selected mask (`[0,0,0,0]` -> xyah `[0, 0, 0, 1]`) is still used as a KF observation when its
   affinity exceeds 0.3; this drags the KF state towards the image origin. The original `cv` mode keeps this
   behaviour; the adaptive modes skip such observations (`motion_skip_invalid_obs`, see
   `docs/motion_models.md`).
2. KF state survives `reset_state()` (see 9).
3. Debug `history` code is disabled with `if False:`.
4. `high_res_multibboxes[best_iou_inds]` indexes a list with a 1-element tensor (works, fragile).
