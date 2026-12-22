#!/usr/bin/env bash
# compute_v1 launcher. Every step resumes/skips finished work; rerun the same command after a stop.
# Usage: bash compute_v1/run.sh gate|sd|shallow|gate-sd|summarize   (run inside screen; see PROTOCOL.md)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."   # depth_memory_study/
PY=/home/jem/venvs/ml/bin/python; DATA=/home/jem/jem/data; STEP="${1:-}"; shift || true
case "$STEP" in gate|sd|shallow|pilot-b|pilot-c|gate-sd|summarize) ;; *) echo 'Usage: bash compute_v1/run.sh gate|pilot-b|pilot-c|gate-sd|summarize|sd|shallow'; exit 2;; esac
mkdir -p compute_v1/logs; LOG="compute_v1/logs/${STEP}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$LOG"; exec > >(tee -a "$LOG") 2>&1
echo "== $STEP $(date)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true; df -h /mnt/hdd0 | tail -1
case "$STEP" in
 gate)    $PY -u compute_v1/gate_eval.py --study results_prev --output compute_v1/results_gate --data "$DATA" "$@"
          $PY -u compute_v1/summarize_gate.py compute_v1/results_gate ;;
 sd)      $PY -u compute_v1/sd_train.py --output compute_v1/results_sd --data "$DATA" --run "$@" ;;
 shallow) $PY -u depth_study.py --blocks-per-stage 3 --output compute_v1/results_shallow_b3 --datasets cifar10 cifar100 --memory-read previous --data "$DATA" --run "$@" ;;
 pilot-b) # pilot (jem, Dec 17): CIFAR-100, seeds 0 4 42; SD +- memory, then ConvNet-AIG baseline
          $PY -u compute_v1/sd_train.py --output compute_v1/results_sd --data "$DATA" --datasets cifar100 --seeds 0 4 42 --run "$@"
          $PY -u compute_v1/aig_train.py --output compute_v1/results_aig --data "$DATA" --datasets cifar100 --seeds 0 4 42 --run "$@" ;;
 pilot-c) # pilot: ResNet-20 resnet/memory_fixed/memory_learned, then LM-ResNet and Momentum ResNet baselines
          $PY -u depth_study.py --blocks-per-stage 3 --output compute_v1/results_shallow_b3 --datasets cifar100 --seeds 0 4 42 --memory-read previous --data "$DATA" --run "$@"
          $PY -u compute_v1/history_variants.py --blocks-per-stage 3 --output compute_v1/results_hist_b3 --data "$DATA" --datasets cifar100 --seeds 0 4 42 --run "$@" ;;
 gate-sd) $PY -u compute_v1/gate_eval.py --study compute_v1/results_sd --output compute_v1/results_gate_sd --data "$DATA" "$@"
          $PY -u compute_v1/summarize_gate.py compute_v1/results_gate_sd ;;
 summarize) for r in results_gate results_gate_sd; do [[ -d compute_v1/$r/runs ]] && $PY -u compute_v1/summarize_gate.py compute_v1/$r; done
          CUDA_VISIBLE_DEVICES="" $PY -u compute_v1/compare.py ;;
esac
echo "== $STEP finished $(date)"
