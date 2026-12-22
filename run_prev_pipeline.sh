#!/usr/bin/env bash
# Phase 4 (Nov 25): rerun memory methods with the shortcut reading the PREVIOUS memory M_l-1 (--memory-read previous).
# Old roots are never written. Completed non-memory runs with identical configs are symlinked in, not retrained.
# Usage: bash run_prev_pipeline.sh [all|core|replacements|pattern|depth|final]   (default all; each step resumes)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-/home/jem/venvs/ml/bin/python}"
DATA=/home/jem/jem/data
STEP="${1:-all}"
case "$STEP" in all|core|replacements|pattern|depth|final) ;; *) echo 'Usage: bash run_prev_pipeline.sh [all|core|replacements|pattern|depth|final]'; exit 2;; esac
mkdir -p logs analysis
LOG="logs/prev_pipeline_${STEP}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$LOG"
echo "In another terminal: tail -f $PWD/$LOG"
exec >> "$LOG" 2>&1
run() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }
# reuse OLD NEW: link finished runs whose IDs appear in NEW/plan.json
reuse() { if [[ -d "$1/runs" ]]; then "$PYTHON_BIN" -u reuse_runs.py "$1" "$2"; else echo "No $1; nothing to reuse"; fi; }
MR=(--memory-read previous)

if run core; then
  echo "== Core, previous read (60 memory runs; 90 plain/resnet/two_skip reused from results)"
  "$PYTHON_BIN" -u depth_memory_experiment.py --plan --suite core --output results_prev "${MR[@]}" >/dev/null
  reuse results results_prev
  "$PYTHON_BIN" -u depth_memory_experiment.py --run --suite core --output results_prev --data "$DATA" --workers 0 --resume --retry-failed "${MR[@]}"
fi
if run replacements; then
  echo "== Replacements on previous-read parents (80 memory runs; 50 resnet-parent runs reused)"
  "$PYTHON_BIN" -u train_replacements.py --study results_prev --output replacement_results_prev >/dev/null
  reuse replacement_results replacement_results_prev
  "$PYTHON_BIN" -u train_replacements.py --run --study results_prev --output replacement_results_prev --retry-failed
fi
if run pattern; then
  echo "== Learned pattern from previous-read memory_learned (resnet runs reused from results_pattern)"
  "$PYTHON_BIN" -u pattern_study.py --source results_prev --output results_pattern_prev --data "$DATA" "${MR[@]}" >/dev/null
  reuse results_pattern results_pattern_prev
  "$PYTHON_BIN" -u pattern_study.py --run --source results_prev --output results_pattern_prev --data "$DATA" "${MR[@]}"
fi
if run depth; then
  for N in 10 18; do  # ResNet-62, ResNet-110
    echo "== Depth blocks_per_stage=$N, previous read"
    "$PYTHON_BIN" -u depth_study.py --blocks-per-stage "$N" --output "results_depth_b${N}_prev" --data "$DATA" "${MR[@]}" >/dev/null
    reuse "results_depth_b$N" "results_depth_b${N}_prev"
    "$PYTHON_BIN" -u depth_study.py --run --blocks-per-stage "$N" --output "results_depth_b${N}_prev" --data "$DATA" "${MR[@]}"
  done
fi
if run final; then
  echo "== TOST, previous read"
  "$PYTHON_BIN" -u analyze_equivalence.py --study results_prev --replacements replacement_results_prev --extra results_pattern_prev results_depth_b10_prev results_depth_b18_prev --output analysis/equivalence_prev.csv
fi
echo "PREV PIPELINE STEP '$STEP' COMPLETE"
