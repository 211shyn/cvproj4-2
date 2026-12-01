#!/usr/bin/env bash
# SAMURAI component ablation on the full LaSOT test split (Tiny). Runs sequentially on GPU 2, resumable
# (re-running skips finished sequences).  Reference runs (sam2 / samurai presets) are in results/full_tiny.
#
#   tag                  samurai_mode  min_obj_score_logits  kf_score_weight  isolates
#   sam2_tiny-thr        false         -1                    -                threshold only
#   samurai_tiny-kf0     true          -1                    0.0              memory bank + threshold (no Kalman selection)
#   samurai_tiny-bank    true          0                     0.0              memory bank only
#   samurai_tiny-nothr   true          0                     0.25             Kalman selection + memory bank (no threshold)
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=2
ROOT=${LASOT_ROOT:-/4T_2/GB_datasets/LaSOT}
RID=ablation_tiny
run() {   # model suffix overrides...
  local model=$1 suffix=$2; shift 2
  local ov=(); for o in "$@"; do ov+=(--override "$o"); done
  python run_baseline.py --model "$model" --size tiny --data-root "$ROOT" --run-id $RID \
    "${ov[@]}" --tag-suffix="$suffix" --no-analysis --no-videos
  echo "DONE $model$suffix exit=$?"
}
run samurai -kf0   kf_score_weight=0.0
run sam2    -thr   min_obj_score_logits=-1
run samurai -bank  kf_score_weight=0.0 min_obj_score_logits=0.0
run samurai -nothr min_obj_score_logits=0.0
echo ALL_DONE
