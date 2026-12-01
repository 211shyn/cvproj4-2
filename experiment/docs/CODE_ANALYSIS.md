# SAMURAI code analysis (as implemented in this repo)

Scope: this document describes what the **code in this repository at commit `76ba195`** does, read
directly from the sources, plus a diff review against upstream `facebookresearch/sam2`.
**Not done:** a line-by-line comparison against the SAMURAI paper text (arXiv 2411.11922). Statements
about "what the paper says" are deliberately absent; differences between paper and code are still
an open item (see README, "Not done yet").

Line numbers refer to this commit.

## 1. Inference flow (`scripts/main_inference.py`)

```
build_sam2_video_predictor(cfg, ckpt)                       sam2/build_sam.py:100
  └ hydra compose + instantiate SAM2Base (+ SAM2VideoPredictor)
predictor.init_state(frames_dir, offload_*_to_cpu)           sam2_video_predictor.py:44
predictor.add_new_points_or_box(state, box, frame_idx=0)     <- first-frame GT box (xyxy)
for frame_idx, ids, masks in predictor.propagate_in_video(state):
    └ _run_single_frame_inference -> track_step               sam2_video_predictor.py ~920-980
         ├ _prepare_memory_conditioned_features               sam2_base.py:620   (memory frame selection)
         ├ _forward_sam_heads                                 sam2_base.py:~330-534 (3 mask candidates,
         │                                                    SAMURAI Kalman re-ranking)
         └ memory encoder -> stored in output_dict
    mask > 0 -> tight box [x, y, x_max-x_min, y_max-y_min]     (official script: no +1)
```

Notes that matter for experiments:

* The official script **rebuilds the predictor for every video**. Kalman state is an attribute of the
  *model*, not of the per-video `inference_state` (`sam2_base.py:202-205`:
  `kf_mean`, `kf_covariance`, `stable_frames`, plus debug `history`, `frame_cnt`), so
  `predictor.reset_state()` does **not** clear it. `sambench.inference.runner.reset_model_state` resets
  these explicitly; `tests/test_gpu_pipeline.py::test_state_reset_equals_fresh_model` verifies that
  tracking B after A on one model equals tracking B on a fresh model (bit-identical boxes).
* The official script uses `async_loading_frames=True`; we default to synchronous loading so frame
  loading time is measurable separately (outputs are unaffected).
* SAM 2 resizes every frame to a **square 1024x1024** input. All Kalman/candidate boxes live in that space
  (`sambench.logging.debug_hooks` rescales by `W/1024, H/1024` for analysis).

## 2. Motion modeling (`sam2_base.py:_forward_sam_heads`, lines 419-498; `utils/kalman_filter.py`)

`KalmanFilter` is the classic SORT/ByteTrack-style constant-velocity filter: 8-dim state
`(x, y, a, h, vx, vy, va, vh)` (centre, aspect ratio, height), `std_weight_position=1/20`,
`std_weight_velocity=1/160`. Methods used: `initiate`, `predict`, `update`, `compute_iou`,
`xyxy_to_xyah`, `xyah_to_xyxy`.

Per frame, when `multimask_output` is on (all frames after the prompt frame) and `samurai_mode` is true:

| branch (`kf_branch` in the debug log) | condition | selection of the mask candidate | KF action |
|---|---|---|---|
| `init` (l.421-437) | no KF state yet, or `stable_frames == 0` | argmax of the 3 predicted IoUs | `initiate` from the chosen mask's box; `stable_frames += 1` |
| `warmup` (l.438-458) | `stable_frames < stable_frames_threshold` (15) | argmax of predicted IoU | `predict`; then `update` with the chosen box if its IoU > `stable_ious_threshold` (0.3) (`stable_frames += 1`) else `stable_frames = 0` |
| `kf_weighted` (l.459-498) | `stable_frames >= 15` | argmax of `kf_score_weight * KF-IoU + (1 - kf_score_weight) * predicted IoU` (weight 0.25 in the shipped configs; 0.15 is only the Python default) | `predict`; candidate boxes vs KF box via `compute_iou`; if the chosen candidate's predicted IoU < 0.3 -> `stable_frames = 0` (re-initialise next frame) else `update` |

So the Kalman prior only influences mask choice **after 15 consecutive stable frames**, and a low-confidence
choice resets the filter. `kf_ious` (per-candidate) exists only in the third branch; the value stored per
frame for memory selection (`kf_score`) is the *selected* candidate's KF-IoU, `None` otherwise.

## 3. Motion-aware memory selection (`_prepare_memory_conditioned_features`, lines 663-687)

Original SAM 2.1 takes the `num_maskmem-1` (=6) most recent frames. With `samurai_mode`:

1. Walk back from `frame_idx-1` to frame **2** (`range(frame_idx - 1, 1, -1)` -- frames 0 and 1 are never
   candidates; frame 0 is the conditioning frame and is always attended separately),
2. keep frame `i` if `best_iou_score > 0.5` **and** `object_score_logits > 0.0` **and**
   (`kf_score is None` **or** `kf_score > 0.0`) -- thresholds `memory_bank_*` in the config,
3. stop after `max_obj_ptrs_in_encoder - 1` valid frames (`max_obj_ptrs_in_encoder` is not set in the configs, so the constructor default 16 applies -> 15),
4. always append `frame_idx-1` if it is not already valid,
5. the 6 *last* valid indices become the spatial memories (`t_pos` 1..6).

Object pointers (`max_obj_ptrs_in_encoder`) use the unchanged original code path.
Side effect: the loop calls `.item()` on GPU tensors for up to `frame_idx` frames per frame
(a host sync each); expect a (small) speed cost vs the baseline.

`sambench.logging.debug_hooks.memory_frames_for` *mirrors* this rule for logging;
`test_logged_memory_frames_match_model` checks the mirror against the number of memory frames the
model's attention actually receives.

## 4. Is `samurai_mode=false` the original SAM 2.1?

Method: diff of this fork against upstream `facebookresearch/sam2` history. The fork's `sam2/sam2/` package
equals upstream commit **`c2ec8e1`** (2024-10-14, "remove unused paths (#384)") plus these edits:

| file | edit |
|---|---|
| `modeling/sam2_base.py` | SAMURAI hyper-parameters/state, Kalman branches, memory-bank selection, 2 extra return values from `_forward_sam_heads`, `best_iou_score`/`kf_ious` stored in `current_out`, **`is_obj_appearing = score > self.min_obj_score_logits` instead of `> 0`** |
| `sam2_video_predictor.py` | stores `best_iou_score` and `kf_score` in the compact per-frame output (2 lines + comments) |
| `utils/misc.py` | one line commented out in `AsyncVideoFrameLoader` (`self.images[index] = img`; only matters with async loading) |
| `configs/samurai/*` | new; identical to `configs/sam2.1/*` plus the SAMURAI block |

Consequences:

1. **`samurai_mode: false` alone is not the original SAM 2.1.** `min_obj_score_logits` defaults to `-1`
   (and the SAMURAI configs also set `-1`), versus `0` upstream. It changes when an object is declared
   absent (`low_res_multimasks` become `NO_OBJ_SCORE`, object pointer uses `no_obj_ptr`). The `sam2` preset
   therefore sets **both** `samurai_mode=false` and `min_obj_score_logits=0.0`
   (`sambench/inference/modes.py`), and the built model's flags are asserted after construction.
2. With both overrides the non-SAMURAI branches in `_forward_sam_heads` and
   `_prepare_memory_conditioned_features` are textually the upstream code.
3. Empirical check (`scripts/verify_baseline_equivalence.py`): same weights/prompt/precision/box extraction,
   untouched upstream `c2ec8e1` in a subprocess vs the `sam2` preset, two 200-frame clips from the SAM 2 demo
   video: **200/200 identical boxes on both clips** (`docs/baseline_equivalence_sample_clip_boy-1.json`;
   girl-1 gave the same result). On these clips the *naive* variant (`samurai_mode=false` only) was also
   identical because the object stayed visible with scores > 0, so the **practical impact of the
   `min_obj_score_logits` difference is not yet measured** -- it needs sequences with occlusion
   (LaSOT).
4. Against upstream **HEAD** the outputs are *not* identical (e.g. 74.5% identical boxes on one clip,
   min IoU 0.40): HEAD contains later changes (VOS-optimised predictor, attention/numerics changes) and
   this fork predates them. Baseline == "SAM 2.1 as of Oct 2024", not "SAM 2.1 latest".
5. Minor config drift: the fork's `configs/sam2.1/sam2.1_hiera_t.yaml` has `feat_sizes: [32,32]` for the RoPE
   attention where upstream HEAD has `[64,64]`; at run time the RoPE frequencies are recomputed for the actual
   64x64 feature map, and the bit-identical result above shows no effect.

## 5. Quirks noticed (not changed -- documented only)

* `high_res_multibboxes[best_iou_inds]` (l.498) indexes a Python list with a 1-element tensor (works through
  `__index__`; fragile).
* `kf_score_weight` is 0.25 in all shipped configs but 0.15 as the constructor default -- an experiment that
  builds the model without the SAMURAI config block silently uses 0.15.
* The returned box semantics `w = x_max - x_min` (no +1) make predicted boxes one pixel smaller than the
  inclusive extent; the LaSOT evaluation (inclusive convention) therefore slightly penalises tight masks. We keep
  the official behaviour to stay comparable with the paper pipeline.
* An empty mask yields `[0,0,0,0]`; the evaluator (pytracking-style) replaces zero-size predictions by the
  previous box.
