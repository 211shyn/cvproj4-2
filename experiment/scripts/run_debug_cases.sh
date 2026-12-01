#!/usr/bin/env bash
# Re-run the three degradation case studies with --debug for every ablation variant (GPU 2, same code path).
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=2
ROOT=${LASOT_ROOT:-/4T_2/GB_datasets/LaSOT}
RID=debug_cases_tiny
V="--videos rubicCube-1 licenseplate-15 goldfish-10"
C="--size tiny --data-root $ROOT --run-id $RID $V --debug --no-analysis --no-videos"
python run_baseline.py --model sam2 $C
python run_baseline.py --model sam2 $C --override min_obj_score_logits=-1 --tag-suffix=-thr
python run_baseline.py --model samurai $C --override kf_score_weight=0.0 --override min_obj_score_logits=0.0 --tag-suffix=-bank
python run_baseline.py --model samurai $C --override kf_score_weight=0.0 --tag-suffix=-kf0
python run_baseline.py --model samurai $C --override min_obj_score_logits=0.0 --tag-suffix=-nothr
python run_baseline.py --model samurai $C
echo ALL_DONE
