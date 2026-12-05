# Does motion-aware memory selection keep the memory bank clean? A feature-level study of SAM 2.1 and SAMURAI

All numbers come from `results/full` (DAVIS-2017 val, 30 videos / 61 objects; MOSE train, seeded 150-video
sample / 368 objects) unless marked *pilot*. Statistics are video-level paired comparisons with 95%
bootstrap CIs and Wilcoxon signed-rank tests. Frames of one video are never treated as independent samples.

## 1. Abstract

We instrumented SAM 2.1 and SAMURAI (same `sam2.1_hiera_base_plus` checkpoint, training-free) to log every
memory the memory encoder generates and every memory that actually enters memory attention: 1.28 M query–memory
pairs over 27,942 object-frames per model (5.1 M pairs in total). We pooled `maskmem_features` (GAP and mask-guided) and `obj_ptr`, and
compared four models that add SAMURAI's changes one at a time:

1. SAM 2.1;
2. + SAMURAI's object-presence threshold (`min_obj_score_logits` −1);
3. + Kalman-filter mask selection (= *SAMURAI motion-only*);
4. + motion-aware memory selection (= SAMURAI).

Logging is verified to be bit-identical to un-instrumented inference.

* **Motion-aware memory selection does reduce memory contamination**, and most strongly where it matters:
  * on MOSE, low-quality spatial memories in use (GT IoU < 0.3, conditioning frame excluded) fall from
    10.9% (motion-only) and 11.6% (SAM 2.1) to **8.9%**;
  * memories from frames where the object is absent fall from 15.2% to **7.7%**;
  * in the 5 queries before a tracking failure, contamination falls from 22.9% to **15.7%**;
  * during recovery it falls from 36.6% to **24.8%**.
* **This does not translate into better J&F.**
  * SAMURAI − motion-only: −0.4 (DAVIS) and −0.2 (MOSE) J&F per video, both n.s.
  * SAMURAI − SAM 2.1: −0.3 on DAVIS (bootstrap CI includes 0; Wilcoxon p = 0.04, with SAM 2.1 better in 22 of 30
    videos, by small margins) and **−3.4 on MOSE (p = 0.001)**.
  * The MOSE loss is explained almost entirely by the **object-presence threshold** that ships with the SAMURAI
    config (−3.4, p = 1e-4). Kalman mask selection contributes +0.1 (n.s.).
* The selection is **gated by the decoder's own predicted IoU**. That score tracks GT IoU well in aggregate
  (ρ = 0.80–0.91) but less well within an object (median ρ 0.63–0.75). The motion score is weak (ρ ≈ 0.25) and
  missing in ~30% of frames. Gating on confidence creates a failure mode we call **sticky contamination**: a
  confidently wrong memory can stay in the bank for up to 39 queries, whereas the SAM 2 recency rule caps any
  memory at 6. This explains the largest DAVIS loss (lab-coat, −12.6 J&F).
* In feature space, the four models are **indistinguishable at the population level** (fully interleaved
  joint t-SNE; reference drift within 0.02 cosine). Mask-guided memory drift is moderately associated with
  tracking quality (step-wise drift vs GT IoU ρ ≈ −0.4 to −0.5). GAP memory is dominated by scene content and
  barely reflects the mask.

## 2. Research Motivation

SAM 2 stores one *spatial memory* (`maskmem_features`, the memory encoder's fusion of the image feature and the
predicted mask) and one *object pointer* (`obj_ptr`, a projection of the mask-decoder output token) per frame.
For each new frame it cross-attends to the conditioning (prompt) frame plus the 6 most recent frames. Every
recent prediction therefore enters memory, wrong ones included. SAMURAI (Yang et al., 2024) adds a Kalman
filter (KF) to choose among the decoder's candidate masks, and a *motion-aware memory selection* that admits
a past frame only if its mask-affinity, object and motion scores pass thresholds. The claimed benefit is less
*memory contamination*: errors that feed back into later predictions. This study measures that claim at the
level of the memory tensors themselves, separating it from the KF mask-selection effect.

## 3. Research Questions

* **RQ1** How do memories SAMURAI selects differ from those it rejects?
* **RQ2** How do memory representations change around occlusion and tracking failure?
* **RQ3** Is SAMURAI's object representation more temporally consistent than SAM 2's?
* **RQ4** How do the selection scores relate to the actual (GT) quality of a memory?
* **RQ5** Does motion-aware selection reduce the use of low-quality memory?

No hypothesis was assumed true. The pilot video lists were fixed from GT statistics alone, before any model output was read.

## 4. Background: SAM 2 and SAMURAI (as implemented in this repository)

Read from `sam2/sam2/modeling/sam2_base.py` at commit `76ba195` (original SAMURAI `master`):

* **Memory encoder** (`_encode_new_memory`): `maskmem_features = MemoryEncoder(pix_feat, sigmoid(mask)·20−10)`,
  shape **[1, 64, 64, 64]** for Hiera-B+ at 1024² input (`mem_dim` 64, stride 16). A learned
  `no_obj_embed_spatial` is added when the object score is ≤ 0. The tensor is stored in **bfloat16**
  in the inference state.
* **Object pointer**: `obj_ptr` **[1, 256]** = `obj_ptr_proj(sam_output_token)`, mixed with a learned
  `no_obj_ptr` when the object is judged absent. It is split into 4 tokens of 64 for attention.
* **Memory attention input** (`_prepare_memory_conditioned_features`): the conditioning frame(s) (t_pos 0),
  up to `num_maskmem−1 = 6` non-conditioning spatial memories, and the object pointers of the conditioning
  frame plus the last 15 frames.
  * **SAM 2 rule:** spatial memories = frames q−1 … q−6.
  * **SAMURAI rule:** scan i = q−1 down to **2**. Keep i if `best_iou_score > 0.5` *and*
    `object_score_logits > 0` *and* (`kf_score is None` *or* `kf_score > 0`). Stop at 15 kept frames, then
    force-append q−1 and use the last 6. Consequences visible in the logs: **frame 1 is never
    score-selected** (the loop stops at 2), and kept memories can be arbitrarily old.
  * **Object pointers: identical rule in both models.** SAMURAI's selection acts on the spatial memory only.
* **SAMURAI mask selection** (`_forward_sam_heads`): until the KF has been stable for 15 frames it uses argmax
  predicted IoU. After that it uses argmax of `0.25·IoU(KF box, mask box) + 0.75·predicted IoU`. `kf_score`
  (the *motion score*) is only defined in that stable regime (`None` otherwise).
* Shipped SAMURAI configs also lower `min_obj_score_logits` to −1 (upstream SAM 2: 0). In this study the
  SAM 2 baseline uses 0, and both SAMURAI variants keep −1.

## 5. Experimental Setup

| Item | Setting |
|---|---|
| Checkpoint | `sam2.1_hiera_base_plus.pt` (same file for every model) |
| Models | `sam2` (SAM 2.1, `min_obj_score_logits`=0); `sam2_objthr_m1` (SAM 2.1 rules, threshold −1, a control added after the main run to remove a confound); `samurai_motion_only` (KF mask selection + SAM 2 memory rule, threshold −1); `samurai` (original SAMURAI) |
| Inference | training-free, 1024² input, bf16 autocast, first-frame GT mask prompt, forward propagation, each object tracked separately (batch 1), objects merged by score (`vos_inference.py` rule), no post-processing |
| State reset | `reset_state()` + explicit KF reset before **every** object (the original code leaks KF state across objects/videos) |
| Datasets | DAVIS-2017 **val** (30 videos, 61 objects); MOSE **train**, seeded random sample of 150 videos (MOSE valid has no public GT) |
| Pilot | 5 + 5 videos chosen by a fixed GT-statistics rule (occlusion, fast motion, scale change, multi-object, normal) |
| GPU | physical GPU 3 only (`CUDA_VISIBLE_DEVICES=3`, `cuda:0`), RTX PRO 6000 Blackwell; peak memory ≤ ~9 GB |
| Seeds | t-SNE 42 / 123 / 2026; subsampling 42; bootstrap 0 |

## 6. Feature Extraction Method

After each object's propagation, the bank tensors are read from the inference state: exactly what memory
attention consumes, no gradients, then moved to CPU. Spatial maps are **not** saved by default
(`extraction.save_spatial_maps`).

* **GAP**: `maskmem_features.float().mean((−2,−1))` gives a 64-d vector. The shape is read from the tensor.
* **Mask-guided average pooling (MGAP)**: the stored `pred_masks` are **logits** ([1,1,256,256]; −1024 =
  "absent"). The weights are `sigmoid(logits)` area-averaged to the 64×64 memory grid, which matches the
  sigmoid the memory encoder applies. A mask with **no pixel of logit > 0 is empty**: its MGAP vector is NaN,
  `is_empty_mask=True`, and it is excluded from MGAP analyses. Empty-mask frequencies are reported separately.
* **obj_ptr**: 256-d, analysed separately and never concatenated with `maskmem` features.
* Every vector is stored raw and L2-normalised. All distances are cosine distances on L2-normalised vectors.
* GT IoU is computed post hoc between each object's **raw, pre-merge** binary mask (logit > 0 at video
  resolution; this is the mask the memory encoder saw) and the GT. It is undefined (null) when both are
  empty, and frames with no GT object are flagged `gt_present=False`. Predicted IoU (`mask_affinity_score`)
  and GT IoU are separate columns.

## 7. Memory Selection Logging

The per-frame dicts in `inference_state["output_dict"]` are wrapped in `TracedDict`, a `dict` subclass.
While `_prepare_memory_conditioned_features(q)` runs, every read of `"maskmem_features"` (spatial memory
concatenated into attention), `"obj_ptr"` (pointer used), and `"best_iou_score"` (frame scanned by SAMURAI's
filter) is recorded.

* **Generated** memories are one per object-frame.
* **Candidate** memories for query q are every memory in the bank: the conditioning frame and all frames before q.
* **Selected** memories are those actually read into the attention input.

Each Query–Memory pair gets a row with `is_selected` (spatial), `is_selected_obj_ptr`,
`is_conditioning_frame`, `is_recent_frame`, `selection_reason`, `temporal_distance`, the memory's scores, and
both GT IoUs.

**Validation.**

1. With logging and the shared image-feature cache enabled, the per-frame output logits are
   **bit-identical** to an un-instrumented predictor for all 3 models × 5 objects × 2 videos.
2. A GPU unit test checks that SAM 2's logged spatial set is exactly {0, q−6…q−1}, that every SAMURAI
   non-forced memory passes the filter when re-evaluated from stored scores, and that pointers are
   {0, q−15…q−1}.
3. 13 unit tests pass: GAP shape, MGAP, empty mask, selection-logging, GT IoU, and feature–metadata alignment.
4. The consolidation step asserts feature-id / metadata alignment and that the empty-mask flags match the NaN MGAP rows.

## 8. t-SNE Analysis (qualitative only)

**Settings.** sklearn 1.7.2 `TSNE(perplexity=30, learning_rate="auto", init="pca", max_iter=2000, random_state=42)`.

* All models are fitted **jointly**, in one embedding per dataset × feature type. Joint PCA to 50-d is applied
  first, because the joint matrix is fitted together.
* Inputs are L2-normalised vectors. MGAP rows with empty masks are excluded.
* DAVIS uses all points (15.9 k; MGAP 15.6 k). MOSE uses a **paired** subsample of 20 k points: the same
  object-frames for every model, drawn from 95.8 k.
* Per-video joint embeddings are made for the 10 case-study (pilot) videos.
* Sensitivity grid: perplexity {5, 15, 30, 50} × seed {42, 123, 2026} on 6 k paired points, for every dataset
  and feature type. Trustworthiness (k=10) is 0.99–1.00 in every run, and the global layout is stable across
  seeds (`S1_*`).

**What the plots show.**

* **RQ3, model comparison** (`02_*`, `S1_*`): for every feature type the four models are completely interleaved.
  The same object-frame from different models lands at the same location. t-SNE shows **no model-level
  difference in representation**.
* **GAP memory** forms one thin strand per object (`02_*_maskmem_gap`, `07_*`). The strands carry scene/video
  identity rather than object identity. Two objects in the same video share a strand: object-identity
  silhouette is 0.19 on DAVIS and −0.03 to −0.05 on MOSE. **Mask-guided** pooling separates objects much
  better (silhouette 0.45–0.46 on DAVIS, 0.19–0.22 on MOSE; `03_*`).
* **RQ1** (`01_*`): for a single query, SAMURAI's selected and rejected candidates sit on the *same* object
  strand. The selected ones are typically the recent end, and rejected ones sit inside the strand, not in a
  separate region. Selection frequency is high for most memories, and the low-frequency points are scattered
  rather than clustered. Over all SAMURAI query–candidate pairs (Δt ≤ 16), the GT-IoU distributions of
  selected and rejected memories overlap heavily (panels d–e).
* **RQ2** (`05_*`, `06_*`, `04_*`): failure frames (IoU < 0.3) and occlusion-proxy frames appear as short
  excursions at the ends of strands, or as small separate clusters (in MGAP, often near `no_obj_embed`).
  They are not a common "failure region" shared by objects.
* **RQ4** (`07_*`): along the strands, mask-affinity colour follows GT-IoU colour closely. The object score is
  nearly uniform, and the motion score is patchy (missing for the first ≥ 15 frames after every KF re-init).

> The cluster sizes, inter-cluster distances, and global arrangement in these plots are **not** evidence
> of quality. Every quantitative claim below is computed in the original feature space.

## 9. Quantitative Evaluation

### 9.1 Segmentation quality (J&F, DAVIS protocol: per object, first and last frame excluded, averaged over objects)

| Model | DAVIS J | DAVIS F | **DAVIS J&F** | MOSE J | MOSE F | **MOSE J&F** |
|---|---|---|---|---|---|---|
| SAM 2.1 | 86.73 | 92.72 | **89.72** | 74.20 | 81.51 | **77.85** |
| + obj-thr −1 | 86.93 | 93.06 | 90.00 | 71.38 | 78.88 | 75.13 |
| + KF mask selection (= motion-only) | 86.90 | 93.01 | 89.96 | 71.44 | 78.98 | 75.21 |
| + memory selection (= SAMURAI) | 85.91 | 91.98 | 88.94 | 71.95 | 79.53 | 75.74 |

The SAM 2.1-B+ result (89.7) is in line with published SAM 2 DAVIS-17 val results (about 90 J&F). This
serves as a sanity check of the pipeline; it is not a reproduction claim.

**Video-level paired J&F differences** (mean over videos; 95% bootstrap CI; Wilcoxon p):

| Step | DAVIS (n=30) | MOSE (n=150) |
|---|---|---|
| obj-thr −1 − SAM 2.1 | +0.18 [−0.04, +0.59], p=0.74 | **−3.41 [−5.88, −1.21], p=1e-4** |
| KF mask sel. (motion-only − obj-thr) | −0.06 [−0.16, 0.00], p=0.09 | +0.14 [−0.02, +0.34], p=0.80 |
| memory sel. (SAMURAI − motion-only) | −0.41 [−1.25, +0.02], p=0.94 | −0.15 [−1.33, +0.93], p=0.89 |
| SAMURAI − SAM 2.1 (total) | −0.29 [−1.32, +0.51], p=0.04 | **−3.43 [−5.66, −1.54], p=0.001** |

The total SAMURAI − SAM 2.1 change on MOSE is almost exactly the threshold effect. With threshold −1 the model
keeps reporting the object after it disappears: on GT-absent frames the share of correctly empty
predictions drops from 78.8% to 55.9%. MOSE has many disappearing objects (3,691 GT-absent object-frames per
model, 15% of frames); DAVIS has very few (55).

### 9.2 Memory-feature metrics (cosine distances on L2-normalised vectors, conditioning frame excluded)

| Feature | Model | ref. cos sim (DAVIS / MOSE) | step-wise drift | selected-memory drift | intra-obj | inter-obj (same video) | silhouette (obj id) |
|---|---|---|---|---|---|---|---|
| maskmem GAP | SAM 2.1 | 0.969 / 0.971 | 0.0012 / 0.0030 | 0.029 / 0.028 | 0.029 / 0.023 | 0.045 / 0.038 | 0.20 / −0.03 |
| | SAMURAI | 0.969 / 0.972 | 0.0012 / 0.0038 | 0.028 / **0.020** | 0.029 / 0.025 | 0.046 / 0.037 | 0.19 / −0.04 |
| maskmem MGAP | SAM 2.1 | 0.845 / 0.721 | 0.016 / 0.051 | 0.146 / 0.267 | 0.127 / 0.219 | 0.625 / 0.606 | 0.46 / 0.22 |
| | obj-thr −1 | 0.844 / 0.704 | 0.017 / 0.054 | 0.146 / 0.285 | 0.128 / 0.233 | 0.625 / 0.604 | 0.46 / 0.20 |
| | motion-only | 0.844 / 0.703 | 0.017 / 0.054 | 0.147 / 0.285 | 0.128 / 0.233 | 0.626 / 0.604 | 0.46 / 0.19 |
| | SAMURAI | 0.842 / 0.708 | 0.018 / 0.055 | 0.147 / 0.275 | 0.131 / 0.230 | 0.625 / 0.603 | 0.45 / 0.21 |
| obj_ptr | SAM 2.1 | ref = cond. frame: −0.04 / 0.08; ref = first tracked frame: 0.73 / 0.55 | 0.10 / 0.14 | — | 0.22 / 0.34 | 0.30 / 0.46 | −0.22 / −0.53 |
| | SAMURAI | −0.02 / 0.07; 0.72 / 0.57 | 0.12 / 0.15 | — | 0.24 / 0.34 | 0.30 / 0.44 | −0.22 / −0.54 |

(The full table for all four models is in `metrics/feature_metrics.csv`.)

* **Temporal consistency (RQ3).** Differences between models are an order of magnitude smaller than
  differences between datasets. For MGAP reference drift on MOSE, SAMURAI is *higher* than SAM 2.1 by +0.019
  [+0.010, +0.030] (p = 2e-4), and it is lower than motion-only by −0.003 [−0.010, +0.003] (Wilcoxon
  p = 0.004; the CI includes 0). The SAM 2.1 advantage comes from the threshold, not from memory selection:
  obj-thr −1 and motion-only both drift 0.019 more than SAM 2.1. SAMURAI's selected GAP memories are closer
  to the reference on MOSE (0.020 vs 0.028) simply because SAMURAI can keep older memories.
* **obj_ptr.** The conditioning frame's pointer comes from the mask-input path and is roughly orthogonal to
  every tracked pointer (cos ≈ 0). A frame-0 reference is therefore meaningless for `obj_ptr`, and we also
  report a first-tracked-frame reference. Pointers do not separate objects at all (negative silhouette). They
  appear to encode the *state* (present / absent, scale) more than identity.

### 9.3 Drift vs. tracking quality (pooled Spearman ρ with GT IoU; GT-present, non-conditioning frames)

| Feature | Drift | DAVIS (SAM 2.1 / SAMURAI) | MOSE (SAM 2.1 / SAMURAI) | mean drift at failure vs normal frames (MOSE, SAMURAI) |
|---|---|---|---|---|
| MGAP | reference | −0.35 / −0.35 | −0.31 / −0.31 | 0.44 vs 0.25 |
| MGAP | step-wise | **−0.52 / −0.52** | **−0.41 / −0.41** | 0.100 vs 0.039 |
| MGAP | selected-memory | −0.33 / −0.35 | −0.30 / −0.29 | 0.40 vs 0.24 |
| GAP | reference | −0.11 / −0.11 | −0.03 / −0.02 | 0.035 vs 0.017 |
| obj_ptr | ref. (1st tracked) | −0.06 / −0.02 | −0.16 / −0.13 | 0.45 vs 0.33 |

Drift is associated with failure, but only moderately, and the association is the same for every model. The
per-object median ρ (−0.2 to −0.3) is weaker than the pooled value, which mixes objects. Large drift also
occurs with correct tracking (appearance and scale change). The `08_*` case curves illustrate this: on
lab-coat, SAMURAI tracks the wrong phone from frame 19 onward, yet its GAP drift curve is identical to
SAM 2.1's, because the object is small and GAP is dominated by the scene. **High drift is not by itself
evidence of contamination, and low GAP drift is not evidence of correct tracking.**

### 9.4 Selection scores vs. memory quality (RQ4) (GT-present, non-conditioning frames)

| Score | DAVIS ρ (pooled / per-object median) | MOSE ρ | availability |
|---|---|---|---|
| mask affinity (decoder-predicted IoU) | 0.91 / 0.73 | 0.80 / 0.63 | all tracked frames |
| object score (logit) | 0.43 / 0.22 | 0.54 / 0.34 | all frames |
| motion score (KF-box IoU, SAMURAI only) | 0.23 / 0.09 | 0.27 / 0.14 | 74% (DAVIS) / 66% (MOSE): `None` until 15 stable frames, and after every re-init |

Predicted IoU and GT IoU are different quantities: the first is a model output, the second is post-hoc
ground truth (`11_*`). Predicted IoU is the informative score. In aggregate it is fairly well calibrated, but
it is noisier within an object and systematically low for small objects. On lab-coat object 1 (a phone,
GT IoU 0.36–0.68 in frames 1–11), every correct frame had predicted IoU 0.34–0.49 and so failed SAMURAI's
> 0.5 gate. The wrong-phone frames 12–14 had predicted IoU 0.51–0.85 and passed. The motion score adds
little: by construction it rewards masks that agree with the KF, including a consistently tracked distractor.

## 10. Memory Contamination Analysis (RQ5)

Contamination rate = selected low-quality memories / selected *evaluable* memories. Usage is counted once
per query that uses the memory. Memories whose frame has no GT object are excluded from both numerator and
denominator and are reported separately. The table shows spatial memory at IoU < 0.3; full sensitivity
(0.1 / 0.3 / 0.5), the unique-memory variant, and excluded counts are in `metrics/memory_contamination.csv`.

| Model | DAVIS all | DAVIS excl. cond. | DAVIS excl. cond.+forced | MOSE all | MOSE excl. cond. | MOSE excl. cond.+forced | MOSE: use of GT-absent memories |
|---|---|---|---|---|---|---|---|
| SAM 2.1 | 3.73% | 3.62% | 3.61% | 9.67% | 11.62% | 11.57% | 15.2% (20,349 uses excluded) |
| + obj-thr −1 | — | 3.40% | — | — | 11.21% | — | 15.2% |
| motion-only | 3.55% | 3.40% | 3.40% | 9.04% | 10.87% | 10.82% | 15.2% |
| **SAMURAI** | **3.47%** | **3.31%** | **3.12%** | **7.49%** | **8.92%** | **8.48%** | **7.7%** (9,976) |

* **Video-level, MOSE, excl. cond., IoU < 0.3:** SAMURAI − SAM 2.1 = −2.1 pp [−3.5, −0.9], p < 1e-4.
  SAMURAI − motion-only = −0.7 pp [−1.9, +0.7], Wilcoxon p = 4e-4: SAMURAI is better in 50 videos and worse
  in 18, with 81 ties. The ranking SAMURAI < motion-only ≤ obj-thr < SAM 2.1 holds at all three thresholds
  (`10_*`).
* On DAVIS, only 6 of 30 videos ever use a low-quality memory, so no difference is significant.
* **Selected-memory mean GT IoU** (excl. cond., MOSE): 0.747 / 0.750 / 0.753 / **0.769**.
  **Selection quality gain** (selected − candidate mean GT IoU per query, averaged per video, excl. cond.):
  −0.025 / −0.022 / −0.021 / **−0.014** [−0.022, −0.006] on MOSE, and −0.010 / −0.009 / −0.009 / −0.006 (n.s.)
  on DAVIS. Gains are negative for every model because quality degrades over a video, so recent memories
  are on average worse than the whole bank. SAMURAI narrows this gap but does not reverse it.
* **Around failures** (IoU < 0.3 onset; contamination of the spatial memories used):

| Window | SAM 2.1 | obj-thr −1 | motion-only | SAMURAI |
|---|---|---|---|---|
| 5 queries before onset, MOSE (≈137 objects) | 20.3% | 23.1% | 22.9% | **15.7%** |
| 5 queries before onset, DAVIS (8 objects) | 31.4% | 28.1% | 28.1% | **16.9%** |
| recovery (after failure), MOSE | 36.6% | 37.0% | 36.6% | **24.8%** |
| recovery, DAVIS | 32.6% | 34.0% | 34.0% | **19.6%** |
| during failure, MOSE | 81.4% | — | 79.5% | 72.2% |

* **Persistence (sticky contamination, `10b`).** Under the SAM 2 rule every memory is used by at most 6
  queries. Under SAMURAI a low-quality memory is used by **4.9 queries on average** (vs 5.7 for SAM 2.1),
  because many are never admitted. However, **12.9% (MOSE) / 23.9% (DAVIS) of the low-quality memories it
  does admit are still in use more than 6 frames later, up to 39 queries.**
* SAMURAI's filter admits 96.1% (DAVIS) / 83.7% (MOSE) of generated memories. 5.1% / 19.3% of its queries use
  a memory older than 6 frames, and its spatial-memory set differs from motion-only's in 13% / 28% of queries.
  Only 0.7% (DAVIS) / 2.9% (MOSE) of SAMURAI's selected memories are the forced t−1 frame after failing the
  filter.

## 11. Ablation Study

The two SAMURAI mechanisms are **exactly separable** in this code base. `samurai_mode` is read only in
`_forward_sam_heads` (mask selection) and `_prepare_memory_conditioned_features` (memory selection).
Motion-only flips it to `False` for the duration of the second call only, so the original SAM 2 memory rule
runs while KF mask selection stays active. This is a structural switch, not a threshold change.

The first ablation uncovered a third difference between the configs: `min_obj_score_logits` (−1 in
SAMURAI, 0 upstream). It was isolated with the extra `sam2_objthr_m1` control. Results (`13_ablation_comparison`):

| Step | J&F effect (MOSE) | Contamination effect (MOSE, excl. cond.) |
|---|---|---|
| object threshold −1 | **−3.4 (p = 1e-4)** | −1.3 pp (p = 9e-4) |
| KF mask selection | +0.1 (n.s.) | −0.2 pp (n.s.) |
| motion-aware memory selection | −0.2 (n.s.) | −0.7 pp (p = 4e-4; CI includes 0) and roughly halves GT-absent memory use |

The **effect of motion-aware memory selection can be separated from motion modelling**. Its effect on
memory quality is real. Its effect on J&F is near zero on average but **large per video**: 19 of 150 MOSE
videos change by more than 5 J&F, in both directions (−35 to +29). On DAVIS, its entire mean effect comes
from lab-coat (−12.6); the other 29 videos are within ±0.2.

## 12. Failure Case Analysis

* **lab-coat, object 1** (`12_tracking_failure_case_study_davis2017`): at frames 12–14
  all three trackers jump to a second, nearby phone with high confidence. Under the SAM 2 rule (SAM 2.1,
  motion-only) the wrong memories leave the 6-frame window by frame 20, and tracking recovers (IoU ≈ 0.6–0.9).
  Under SAMURAI's rule:
  * the correct frames 1–11 were never admitted (predicted IoU < 0.5);
  * the wrong frames 12–14 were admitted and kept, and are still in the spatial memory at query 20 and beyond;
  * as a result SAMURAI stays on the distractor for the rest of the video (IoU 0), while its GAP feature
    trajectory is indistinguishable from SAM 2.1's (right column).

  This is the sticky-contamination mode: a confidence gate cannot reject a confident error, and once the bank
  holds only filtered frames, the error is not flushed by recency.
* **MOSE** (`12_tracking_failure_case_study_mose`): the largest SAM 2.1–SAMURAI gap among the case-study
  videos. The MOSE losses concentrate in videos where objects leave the frame or are fully occluded, and the
  threshold change produces false-positive re-detections (§9.1).

## 13. Discussion

**Answers to the questions in the brief:**

* *Do SAMURAI's selected memories have higher GT IoU?* Yes, modestly. On MOSE their mean GT IoU is 0.769 vs
  0.753 for motion-only (excl. cond.), and it is lower again for both SAM 2.1 variants. They are still
  *below* the bank average, so selection only partly offsets the general degradation of recent memory. On
  DAVIS the difference is negligible.
* *Does SAMURAI use less low-quality memory?* Yes. Contamination is lower at every threshold, it is roughly
  halved in the queries before a failure and during recovery, and memories from frames where the object is
  absent are used half as often. Admitted errors, however, can persist far longer than the SAM 2 rule allows.
* *Is SAMURAI's temporal representation more stable than SAM 2's?* No measurable improvement. Differences in
  drift, intra/inter-object distance, and silhouette are ≤ 0.02 cosine and mostly due to the object threshold.
  t-SNE shows the models interleaved.
* *Is drift correlated with tracking failure?* Moderately, for mask-guided memory (ρ ≈ −0.3 reference,
  −0.4 to −0.5 step-wise). It is weak for GAP memory and pointers. The relationship is the same for all
  models and is confounded with appearance change.
* *Can memory selection be separated from motion modelling?* Yes, exactly (§11). A third, undocumented
  difference (the object threshold) dominates the J&F change on MOSE.
* *Does better memory selection improve J&F?* Not on average. Cleaner memory is not sufficient, because:
  1. object pointers, which also condition attention, are selected identically in both models;
  2. the conditioning frame and the forced t−1 memory are always present;
  3. filtering by predicted IoU also removes correct but low-confidence memories (small or thin objects) and
     can lock in confident errors;
  4. on DAVIS, contamination under the plain SAM 2 rule is already low (3.6%).
* *What can t-SNE not show?* Population-level differences of a few hundredths in cosine distance; whether a
  memory is correct (the same strand holds correct and wrong frames); causality between memory content and
  the next prediction; and anything about attention weights. In this study, it was the logged selection
  traces and GT IoU, not t-SNE, that revealed the effects.

**Characteristics of SAMURAI's memory bank.**

* *Strengths:* fewer low-quality memories, especially around failures; it stops writing absent-object frames
  into the attention context; and it can reach back to an older good memory after a bad stretch.
* *Limitations:* it relies on the decoder's own confidence; it has no recency limit on admitted errors; the
  motion score is weak and often undefined; it leaves the object-pointer path untouched; and it ships with a
  threshold change that hurts on datasets where objects disappear.

## 14. Limitations

* **MOSE** uses a 150-video *train* sample, because valid has no public GT. Absolute MOSE numbers may be
  optimistic, since the SAM 2 training mix may include MOSE train. The comparison is unaffected because all
  models share the checkpoint.
* **One checkpoint size** (Base+), one prompt type (first-frame GT mask), forward tracking only, and each
  object tracked separately. Results for other sizes or for box prompts (SAMURAI's VOT setting) may differ.
* **Occlusion labels are proxies** derived from GT area (drop below 50% of the 10-frame running max, or zero
  area). DAVIS and MOSE ship no occlusion annotation. Some "occlusions" are really scale changes or
  out-of-view events.
* **Tracking states and contamination** use thresholds (0.1 / 0.3 / 0.5, all reported) on IoU of the *raw*
  per-object mask. Rankings are stable across thresholds.
* **Candidates** are defined as the whole bank. A narrower definition, such as SAMURAI's scan window, changes
  the absolute selection quality gain but not its ordering.
* On **DAVIS**, failure-window statistics rest on only 8 objects.
* **Pooled vectors** discard spatial structure. Full 64×64 maps can be saved (`save_spatial_maps: true`) but
  were not analysed.
* t-SNE runs on 20 k-point paired subsamples for MOSE.
* The `sam2_objthr_m1` control was added after the main run was inspected. It was added to resolve a
  confound, not to search for a result.

## 15. Conclusion

SAMURAI's motion-aware memory selection does what it is designed to do at the memory level: it measurably
lowers contamination, most of all just before failures and during recovery, and it stops absent-object frames
from entering memory attention. Its gate is the decoder's own predicted IoU, so confident errors pass and can
persist indefinitely. On DAVIS-2017 and MOSE with a mask prompt, these two effects roughly cancel in J&F, and
SAMURAI's overall deficit on MOSE comes from its lowered object-presence threshold. Memory representations of
the four models are indistinguishable in feature space. The quantitative logs, not the t-SNE plots, carry the
evidence.

## 16. Reproducibility

* **Code:** branch `research/memory-bank-analysis` (worktree `SAMURAI/cvproj4-2-mba`), cut from `master`
  `76ba195`; experiment code in `experiments/memory_bank_analysis/`. **No file under `sam2/` is modified.**
  `run_info.json` records the git state at run time (the runs used the then-uncommitted experiment code,
  which was later committed unchanged except for analysis-side additions).
* **Environment:** conda `samurai`; Python 3.10.22, PyTorch 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19),
  scikit-learn 1.7.2 (newly installed, no other package changed), NumPy 1.26.4.
* **GPU:** RTX PRO 6000 Blackwell Max-Q, physical GPU 3 (`CUDA_VISIBLE_DEVICES=3`, `cuda:0`), peak memory
  ≤ 8.4 GB. The brief asked for GPU 2; the user chose GPU 3, following the workspace `AGENTS.md`.
* **Checkpoint:** `sam2/checkpoints/sam2.1_hiera_base_plus.pt` (from the main checkout).
* **Data:** `/4T_2/GB_datasets/DAVIS2017/DAVIS` (ImageSets/2017/val.txt); `/4T_2/GB_datasets/MOSE/train` with
  the video list in `configs/pilot_videos_mose_full.txt` (seed 0).
* **Seeds:** t-SNE 42 (+123, 2026), subsampling 42, bootstrap 0, video sampling 0.
* **Configs:** `configs/full.yaml`, `configs/pilot.yaml`.
* **Commands:**
  ```bash
  cd /home/user/Desktop/GB_workspace/SAMURAI/cvproj4-2-mba && conda activate samurai
  CUDA_VISIBLE_DEVICES=3 python -m pytest experiments/memory_bank_analysis/tests -q -p no:cacheprovider
  CUDA_VISIBLE_DEVICES=3 python experiments/memory_bank_analysis/scripts/verify_equivalence.py --config experiments/memory_bank_analysis/configs/pilot.yaml --videos bike-packing india --out experiments/memory_bank_analysis/results/smoke/metrics/equivalence.json
  tmux new-session -d -s mba_full 'bash experiments/memory_bank_analysis/scripts/run_experiment.sh full'
  ```
* **Outputs** (`results/full/`):
  * `features/consolidated_*.npz`: raw + L2 vectors with validity flags;
  * `metadata/frames_all.csv.gz`, `selection_all.csv.gz`, `feature_index_all.csv.gz`;
  * `embeddings/*.npz/json`;
  * `metrics/*.csv/json`;
  * `predictions/<model>/<ds>/<video>/*.png`;
  * `figures/*.png` (300 dpi) and `*.pdf`;
  * `logs/`.
