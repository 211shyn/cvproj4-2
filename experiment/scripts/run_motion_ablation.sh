#!/usr/bin/env bash
# Motion-model ablation (E2-E4) on LaSOT test, Hiera-Tiny, one physical GPU (default 3; override with GPU=<id>).
# E0 (sam2_tiny) and E1 (samurai_tiny = cv) are reused from results/full_tiny after the equivalence check.
#
#   bash scripts/run_motion_ablation.sh equiv          # 1) cv mode == saved SAMURAI run? (5 sequences, ~10 min)
#   bash scripts/run_motion_ablation.sh full <model>   # 2) one model on all 280 sequences, resumable, --debug
#   bash scripts/run_motion_ablation.sh timing         # 3) sequential FPS run, 10 sequences x 5 models (GPU otherwise idle)
#   bash scripts/run_motion_ablation.sh report         # 4) aggregate (CPU)
#
# Run the `full` steps ONE AFTER ANOTHER, not in parallel: init_state keeps a whole video in CPU RAM as
# float32 (~12.6 MB/frame, ~100 GB for an 8k-frame LaSOT video); three parallel runs were OOM-killed on a
# 251 GB machine, and parallel runs gave no throughput gain (GPU-bound: 3 x 22 FPS ~= 1 x 66 FPS).
# Long steps are meant to be started in tmux, e.g.
#   tmux new-session -d -s motion_ca 'bash scripts/run_motion_ablation.sh full samurai-ca 2>&1 | tee results/motion_ablation/motion_ca.log'
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-3}    # one physical GPU -> cuda:0 inside the process (user decision 2026-12-04: GPU 3)
ROOT=${LASOT_ROOT:-/4T_2/GB_datasets/LaSOT}
RES=results/motion_ablation
RID=${RID:-motion_tiny}
SIZE=${SIZE:-tiny}
mkdir -p "$RES"

case "${1:-}" in
  equiv)
    head -5 results/subset_20.txt > "$RES/equiv_5.txt"
    python run_baseline.py --model samurai --size "$SIZE" --data-root "$ROOT" --results-root "$RES" \
      --run-id cv_equiv_$SIZE --videos-file "$RES/equiv_5.txt" --debug --no-analysis --no-videos
    python scripts/compare_predictions.py --a results/full_$SIZE --b "$RES/cv_equiv_$SIZE" --tag samurai_$SIZE \
      --out "$RES/cv_equiv_$SIZE/equivalence.json"
    ;;
  full)
    model=${2:?model: samurai-ca | samurai-adaptive-cv | samurai-adaptive-ca}
    python run_baseline.py --model "$model" --size "$SIZE" --data-root "$ROOT" --results-root "$RES" \
      --run-id "$RID" --debug --no-analysis --no-videos
    echo "DONE $model exit=$?"
    ;;
  timing)
    head -10 results/subset_20.txt > "$RES/timing_10.txt"
    python run_baseline.py --model sam2 samurai samurai-ca samurai-adaptive-cv samurai-adaptive-ca --size "$SIZE" \
      --data-root "$ROOT" --results-root "$RES" --run-id "timing_$SIZE" --videos-file "$RES/timing_10.txt" \
      --no-analysis --no-videos
    ;;
  report)
    python scripts/synthetic_motion_eval.py --out "$RES/synthetic"
    python scripts/motion_ablation_report.py --run-dir "$RES/$RID" --data-root "$ROOT" \
      --reference-run results/full_$SIZE --size "$SIZE" \
      $( [ -d "$RES/timing_$SIZE" ] && echo --fps-run "$RES/timing_$SIZE" )
    ;;
  *)
    sed -n 2,12p "$0"; exit 2 ;;
esac
