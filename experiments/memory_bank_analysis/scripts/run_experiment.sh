#!/usr/bin/env bash
# End-to-end driver.  Usage (from the repo root):
#   bash experiments/memory_bank_analysis/scripts/run_experiment.sh pilot|full [stage ...]
# stages: inference consolidate metrics tsne figures   (default: all, in that order)
# Every stage is resumable / re-runnable on its own; t-SNE and figures never re-run inference.
# Long runs: wrap in tmux, e.g.
#   tmux new-session -d -s mba_full 'bash experiments/memory_bank_analysis/scripts/run_experiment.sh full'
set -euo pipefail
RUN=${1:-pilot}; shift || true
STAGES=${*:-inference consolidate metrics tsne figures}
CFG=experiments/memory_bank_analysis/configs/${RUN}.yaml
S=experiments/memory_bank_analysis/scripts
OUT=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['output_root'])")
mkdir -p "$OUT/logs"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate samurai
export CUDA_VISIBLE_DEVICES=3          # physical GPU 3 only (workspace rule)
export PYTHONPATH=$PWD/sam2            # use this checkout's sam2 sources
for st in $STAGES; do
  echo "=== $st $(date)" | tee -a "$OUT/logs/pipeline.log"
  case $st in
    inference)   python $S/run_inference.py --config $CFG 2>&1 | grep --line-buffered -v 'propagate in video\|frame loading' | tee -a "$OUT/logs/inference.log" ;;
    consolidate) python $S/extract_features.py --config $CFG 2>&1 | tee -a "$OUT/logs/consolidate.log" ;;
    metrics)     python $S/compute_metrics.py --config $CFG 2>&1 | tee -a "$OUT/logs/metrics.log" ;;
    tsne)        python $S/run_tsne.py --config $CFG 2>&1 | tee -a "$OUT/logs/tsne.log" ;;
    figures)     python $S/visualize.py --config $CFG 2>&1 | tee -a "$OUT/logs/figures.log" ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
