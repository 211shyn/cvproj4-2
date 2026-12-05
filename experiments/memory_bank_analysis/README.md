# Memory-bank feature analysis: SAM 2.1 vs SAMURAI

**Question:** does SAMURAI's motion-aware memory selection keep reliable object representations
and reduce memory contamination? We log what enters memory attention, pool the memory-bank
tensors, and compare SAM 2.1, SAMURAI, and a *motion-only* ablation on DAVIS-2017 and MOSE.
The results are in [`report.md`](report.md).

* Branch `research/memory-bank-analysis`, cut from `master` (the original SAMURAI code, commit `76ba195`).
  It is independent of the adaptive-motion / Kalman-filter work on `research/adaptive-motion-samurai`.
* **No file under `sam2/` is modified.** Instrumentation is attached at run time to model *instances*.
* Rules: conda env `samurai`; **physical GPU 3 only** (`CUDA_VISIBLE_DEVICES=3`, inside Python `cuda:0`;
  the brief said GPU 2, the user chose GPU 3 on 2026-12-05); datasets on `/4T_2`; long jobs in tmux.

## Layout
```
configs/   pilot.yaml, full.yaml, pilot_videos_*.txt (+ *_selection.json with the GT-only selection rule & stats)
scripts/   run_inference.py      inference + memory logging + pooled features + predictions + J/F  (GPU)
           verify_equivalence.py logging ON vs a plain predictor: bit-identical check                   (GPU)
           select_videos.py      pilot/full video lists from GT statistics only                          (CPU)
           extract_features.py   consolidation, L2 normalisation, alignment checks                       (CPU)
           compute_metrics.py    all numbers, in the ORIGINAL feature space                              (CPU)
           run_tsne.py           joint t-SNE embeddings (main / sensitivity / per-video), saved          (CPU)
           visualize.py          figures from saved embeddings + tables                                  (CPU)
           run_experiment.sh     driver: inference consolidate metrics tsne figures
utils/     memory_logger.py (TracedDict access tracing, ablation switch), feature_extractor.py,
           metrics.py (IoU, DAVIS J/F, drift, bootstrap), datasets.py (loaders, proxy labels, tracking states)
tests/     13 tests (12 CPU + 1 GPU)
results/{smoke,pilot,full}/{features,metadata,embeddings,figures,metrics,predictions,logs}
```

## Models (one checkpoint: `sam2.1_hiera_base_plus.pt`)
| name | config | mask selection | memory selection |
|---|---|---|---|
| `sam2` | `sam2.1/sam2.1_hiera_b+` + `samurai_mode=false`, `min_obj_score_logits=0` | argmax predicted IoU | last 6 frames + cond. frame |
| `sam2_objthr_m1` (control) | `samurai/sam2.1_hiera_b+` + `samurai_mode=false` (keeps threshold −1) | argmax predicted IoU | SAM 2 rule |
| `samurai_motion_only` | `samurai/sam2.1_hiera_b+` + memory rule switched to SAM 2 | Kalman-weighted (SAMURAI) | last 6 frames + cond. frame (SAM 2) |
| `samurai` | `samurai/sam2.1_hiera_b+` (unchanged) | Kalman-weighted | motion-aware filter (aff. > 0.5, obj > 0, KF-IoU > 0) + forced t-1 |

`samurai_mode` is read in exactly two places in `sam2_base.py`: mask selection in `_forward_sam_heads` and
memory selection in `_prepare_memory_conditioned_features`. The ablation sets it to `False` only while
`_prepare_memory_conditioned_features` runs, so it is an exact separation of the two features, not a
threshold change. Object pointers follow the SAM 2 rule (cond. frame + last 15 frames) in **all three**
models; SAMURAI changes only the spatial memory.

The conditions are the same for all models: same frames, first-frame GT mask prompt, checkpoint, 1024 input,
and bf16 autocast (as in `sam2/tools/vos_inference.py`). Each object is tracked separately (batch size 1,
`vos_separate_inference_per_object`), because SAMURAI's Kalman state is per *model*. The predictions are
merged with the score-based non-overlap rule. SAMURAI's Kalman state is **not** cleared by
`reset_state()`, so `reset_motion_state()` is called before every object in every model.

## How selected memory is identified
The per-frame dicts in `inference_state["output_dict"]` are replaced by `TracedDict` (a `dict` subclass).
While `_prepare_memory_conditioned_features(frame_idx=q)` runs, these reads are recorded:
* a read of `"maskmem_features"` means the spatial memory was concatenated into the attention input (**Selected**, `is_selected`);
* a read of `"obj_ptr"` means the object pointer was used (`is_selected_obj_ptr`);
* a read of `"best_iou_score"` means SAMURAI's filter evaluated the frame (`is_scanned_by_score_filter`).

**Candidates** are every memory already in the bank at query `q`: the conditioning frame and all earlier
frames. **Generated** memories are one per object-frame. `selection_reason` is one of
`conditioning | forced_recent | recent_and_score_pass | score_selected | recency_window | not_selected`.
GT is read only after inference.

**Verified:** with logging and the shared backbone cache on, the outputs are bit-identical to a plain
predictor for all 3 models × 5 objects × 2 videos (`results/smoke/metrics/equivalence.json`).

## Running
```bash
cd /home/user/Desktop/GB_workspace/SAMURAI/cvproj4-2-mba
conda activate samurai
CUDA_VISIBLE_DEVICES=3 python -m pytest experiments/memory_bank_analysis/tests -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES=3 python experiments/memory_bank_analysis/scripts/verify_equivalence.py \
    --config experiments/memory_bank_analysis/configs/pilot.yaml --videos bike-packing india \
    --out experiments/memory_bank_analysis/results/smoke/metrics/equivalence.json
tmux new-session -d -s mba_full 'bash experiments/memory_bank_analysis/scripts/run_experiment.sh full'
# analysis only (no GPU), e.g. after changing t-SNE settings in the config:
bash experiments/memory_bank_analysis/scripts/run_experiment.sh full tsne figures
```
**Resume:** inference skips every `(model, video)` that already has `results/<run>/features/<model>/<ds>/<video>/done`,
and a failure in one video is logged and skipped. Re-running the same command resumes the run.

## Data
* DAVIS-2017 trainval 480p in `/4T_2/GB_datasets/DAVIS2017/DAVIS`, using the 30-video `val` split.
* MOSE in `/4T_2/GB_datasets/MOSE`, from the HF `FudanCVL/MOSE` `MOSE_release.zip`. The **valid split has no
  public per-frame GT**, so GT IoU cannot be computed on it. This study uses a seeded random sample of 150
  **train** videos (`configs/pilot_videos_mose_full.txt`). The SAM 2 paper's training mix lists public VOS
  training sets (MOSE train possibly among them; not verified here), so absolute MOSE numbers may be
  optimistic. Both models share that checkpoint, so the comparison stays fair.
  The 190,765 macOS `._*` files inside the archive were deleted because they break SAM 2's frame loader.

## Deliverables (results/full unless noted)
| # | Item | Location |
|---|---|---|
| 1-2 | code, configs | `scripts/`, `utils/`, `tests/`, `configs/` |
| 3 | memory features (raw + L2, validity) | `features/consolidated_{maskmem_gap,maskmem_mgap,obj_ptr}.npz`, per run `features/<model>/<ds>/<video>/features_raw.npz` |
| 4 | frame-level metadata | `metadata/frames_all.csv.gz` (+ per run `frames.csv.gz`), `metadata/feature_index_all.csv.gz` |
| 5 | memory-selection metadata (query-memory) | `metadata/selection_all.csv.gz` (5.1 M rows) |
| 6 | t-SNE embeddings | `embeddings/*.npz` + `.json` (main, 72 sensitivity runs, per-video) |
| 7 | figures | `figures/*.png` (300 dpi) + `.pdf`; `figure_status.json` |
| 8 | metrics | `metrics/*.csv`, `summary_stats.json`, `score_correlation_matrix.json` |
| 9 | logs | `logs/` (`run_info*.json`: git, versions, GPU, config) |
| 10-11 | README, report | this file, [`report.md`](report.md) |
| 12 | changed files | everything under `experiments/memory_bank_analysis/` is new; **no existing file changed** |
| 13 | commands | §Running above, report §16 |

The large outputs (`features/`, `metadata/`, `embeddings/`, `predictions/`) are git-ignored and stay on disk
(~1 GB). Figures, metrics, and logs are committed.

## Not done / limitations
* MOSE **valid** cannot be evaluated: it has no public per-frame GT. The full MOSE run is a 150-video seeded
  sample of **train**, not all 1,507 train videos. Extending it is just a longer video list, since resume is
  supported.
* Only one checkpoint size (Base+) and only mask prompts. Box prompts (SAMURAI's VOT setting) are not run.
* Occlusion uses GT-area **proxy** labels; no true occlusion annotation exists for these datasets.
* Spatial (64×64) memory maps are not saved by default, so no spatial analysis was done.
* Nothing was uploaded to Google Drive; that waits for the user's go-ahead.
