#!/usr/bin/env bash
# Phase 3 (Oct 30): equivalence tests, linear-only replacements, idle re-benchmark, learned-pattern study, depth scaling.
# Usage: bash run_next_pipeline.sh [all|tost|linear_only|benchmark|pattern|depth|final]   (default all; each step resumes)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-/home/jem/venvs/ml/bin/python}"
DATA=/home/jem/jem/data
STEP="${1:-all}"
case "$STEP" in all|tost|linear_only|benchmark|pattern|depth|final) ;; *) echo 'Usage: bash run_next_pipeline.sh [all|tost|linear_only|benchmark|pattern|depth|final]'; exit 2;; esac
mkdir -p logs analysis
LOG="logs/next_pipeline_${STEP}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$LOG"
echo "In another terminal: tail -f $PWD/$LOG"
exec >> "$LOG" 2>&1
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }

if run tost; then
  echo "== TOST on existing core + replacement results"
  "$PYTHON_BIN" -u analyze_equivalence.py --output analysis/equivalence_existing.csv
fi
if run linear_only; then
  echo "== Linear-only replacements (20 new runs; completed 110 are skipped)"
  "$PYTHON_BIN" -u train_replacements.py --run --study results --output replacement_results --retry-failed
fi
if run benchmark; then
  # Fresh tag: old benchmark.json files stay untouched. Check nvidia-smi first; timings need an idle GPU.
  echo "== Re-benchmark all 130 replacement/control checkpoints (tag idle)"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv || true
  "$PYTHON_BIN" -u benchmark_replacements.py --output replacement_results --tag idle
fi
if run pattern; then
  echo "== Learned pattern as fixed architecture (CIFAR-100, new seeds 1 2 3 5 7; 20 runs)"
  "$PYTHON_BIN" -u pattern_study.py --run --output results_pattern --data "$DATA"
fi
if run depth; then
  for N in 10 18; do  # ResNet-62, ResNet-110
    echo "== Depth scaling blocks_per_stage=$N (CIFAR-100, b128, resnet/memory_fixed/memory_learned; 15 runs)"
    "$PYTHON_BIN" -u depth_study.py --run --blocks-per-stage "$N" --output "results_depth_b$N" --data "$DATA"
  done
fi
if run final; then
  echo "== TOST across all studies"
  "$PYTHON_BIN" -u analyze_equivalence.py --extra results_pattern results_depth_b10 results_depth_b18 --output analysis/equivalence_all.csv
fi
echo "NEXT PIPELINE STEP '$STEP' COMPLETE"
