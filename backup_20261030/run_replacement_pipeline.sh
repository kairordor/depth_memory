#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-/home/jem/venvs/ml/bin/python}"
mkdir -p logs
LOG="logs/replacement_pipeline_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$LOG"
echo "In another terminal: tail -f $PWD/$LOG"
exec >> "$LOG" 2>&1
"$PYTHON_BIN" -u recover_core.py --output results --data /home/jem/jem/data
"$PYTHON_BIN" -u train_replacements.py --run --study results --output replacement_results --retry-failed
"$PYTHON_BIN" -u benchmark_replacements.py --output replacement_results
"$PYTHON_BIN" -u plot_results.py --output results
echo 'CORE + TRAINED REPLACEMENT STUDY COMPLETE'
