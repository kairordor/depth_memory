#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
SUITE="${1:-core}"
if (($#)); then shift; fi
case "$SUITE" in core|sweep|staged) ;; *) echo 'Usage: bash run_study.sh [core|sweep|staged] [extra Python arguments]'; exit 2;; esac
mkdir -p logs
PYTHON_BIN="${PYTHON_BIN:-/home/jem/venvs/ml/bin/python}"
"$PYTHON_BIN" -u depth_memory_experiment.py --run --suite "$SUITE" --resume --download --data /home/jem/jem/data --output results "$@" 2>&1 | tee -a "logs/${SUITE}_$(date +%Y%m%d_%H%M%S).log"
