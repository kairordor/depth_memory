#!/usr/bin/env bash
# compute_v2 launcher (see PROTOCOL.md). Every step resumes/skips finished work; rerun the same command after a stop (one Ctrl+C, never kill -9).
# Usage: bash compute_v2/run.sh test|train|eval|summarize|all   (inside screen). 'all' first waits for the bounded-beta run (results_bounded) to end.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."   # depth_memory_study/
PY=/home/jem/venvs/ml/bin/python; DATA=/home/jem/jem/data; STEP="${1:-}"; shift || true
case "$STEP" in test|train|eval|summarize|all) ;; *) echo 'Usage: bash compute_v2/run.sh test|train|eval|summarize|all'; exit 2;; esac
mkdir -p compute_v2/logs; LOG="compute_v2/logs/${STEP}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$LOG"; exec > >(tee -a "$LOG") 2>&1
echo "== $STEP $(date)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true; df -h /mnt/hdd0 | tail -1
VARIANTS="sdprot gatesd gatesd_smooth modprot"
test_() { CUDA_VISIBLE_DEVICES="" $PY -u compute_v2/test_skip.py; }
train() { for s in 0 4 42; do for v in $VARIANTS; do $PY -u compute_v2/skip_train.py --variant $v --output compute_v2/results_$v --data "$DATA" --seeds $s --run "$@"; done; done; }
eval_() {
 for v in $VARIANTS; do
  $PY -u compute_v2/skip_eval.py --study compute_v2/results_$v --output compute_v2/eval/$v --data "$DATA"
  [ "$v" = modprot ] && continue   # compute_v1 gate_eval has no router multiplier; modprot is evaluated by skip_eval only
  $PY -u compute_v1/gate_eval.py --study compute_v2/results_$v --output compute_v2/gate_all/$v --data "$DATA" --datasets cifar100 --methods resnet
  $PY -u compute_v1/summarize_gate.py compute_v2/gate_all/$v
 done
 # references, read-only: phase-4 ResNet-32, compute_v1 SD ResNet-32 (inverted scaling, all blocks), ResNet-20
 $PY -u compute_v2/skip_eval.py --study results_prev --output compute_v2/eval/ref_resnet32 --data "$DATA"
 $PY -u compute_v2/skip_eval.py --study compute_v1/results_sd --output compute_v2/eval/ref_sd_v1 --data "$DATA"
 $PY -u compute_v2/skip_eval.py --study compute_v1/results_shallow_b3 --output compute_v2/eval/ref_resnet20 --data "$DATA"
}
summ() { $PY -u compute_v2/skip_eval.py --summarize compute_v2/eval; }
case "$STEP" in
 test) test_ ;;
 train) train "$@" ;;
 eval) eval_ ;;
 summarize) summ ;;
 all) while pgrep -f '^/home/jem/venvs/ml/bin/python -u depth_memory_experiment.py --run .*results_bounded' >/dev/null; do sleep 120; done
      echo "== bounded run finished, starting compute_v2 $(date)"; test_; train "$@"; eval_; summ ;;
esac
echo "== $STEP finished $(date)"
