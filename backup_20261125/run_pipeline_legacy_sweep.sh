#!/usr/bin/env bash
# Complete the unchanged staged study, then evaluate saved checkpoints.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-/home/jem/venvs/ml/bin/python}"
mkdir -p logs
LOG="logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
echo "Pipeline log: $PWD/$LOG"
echo "Follow in another terminal: tail -f $PWD/$LOG"
# Direct output to a file so interrupting a tee process cannot break Python stdout.
exec >> "$LOG" 2>&1
"$PYTHON_BIN" -u depth_memory_experiment.py --run --suite staged --resume --retry-failed --download --data /home/jem/jem/data --output results
"$PYTHON_BIN" -u evaluate_efficiency.py --study results --check-ready
"$PYTHON_BIN" -u evaluate_efficiency.py --study results --output efficiency_results --data /home/jem/jem/data
"$PYTHON_BIN" -u plot_results.py --output results
echo 'BOTH PHASES COMPLETE'
