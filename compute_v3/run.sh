#!/usr/bin/env bash
# compute_v3 launcher (experiment E, see PROTOCOL.md). Every step resumes/skips finished work; rerun the same command after a stop (one Ctrl+C, never kill -9).
# Usage: bash compute_v3/run.sh test|train|eval|summarize|all   (inside screen)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."   # depth_memory_study/
PY=/home/jem/venvs/ml/bin/python; DATA=/home/jem/jem/data; STEP="${1:-}"; shift || true
case "$STEP" in test|train|eval|summarize|all) ;; *) echo 'Usage: bash compute_v3/run.sh test|train|eval|summarize|all'; exit 2;; esac
mkdir -p compute_v3/logs; LOG="compute_v3/logs/${STEP}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$LOG"; exec > >(tee -a "$LOG") 2>&1
echo "== $STEP $(date)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true; df -h /mnt/hdd0 | tail -1
VARIANTS="modhist_s modhist_v"
test_() { CUDA_VISIBLE_DEVICES="" $PY -u compute_v3/test_v3.py; }
train() { for s in 0 4 42; do for v in $VARIANTS; do $PY -u compute_v3/skip_train_v3.py --variant $v --output compute_v3/results_$v --data "$DATA" --seeds $s --run "$@"; done; done; }
eval_() {
 mkdir -p compute_v3/eval; [ -e compute_v3/eval/modprot ] || ln -s ../../compute_v2/eval/modprot compute_v3/eval/modprot   # reference, read-only
 for v in $VARIANTS; do $PY -u compute_v3/skip_eval_v3.py --study compute_v3/results_$v --output compute_v3/eval/$v --data "$DATA"; done
}
summ() { $PY -u compute_v3/skip_eval_v3.py --summarize compute_v3/eval; $PY -u compute_v3/compare_v3.py; }
case "$STEP" in
 test) test_ ;;
 train) train "$@" ;;
 eval) eval_ ;;
 summarize) summ ;;
 all) test_; train "$@"; eval_; summ ;;
esac
echo "== $STEP finished $(date)"
