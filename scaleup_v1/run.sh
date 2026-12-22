#!/usr/bin/env bash
# scaleup_v1 launcher (see PROTOCOL.md). Existing trainers/evaluators unchanged; only datasets/seeds differ; writes only under scaleup_v1/.
# Every step resumes/skips finished work; rerun the same command after a stop (one Ctrl+C, never kill -9).
# Usage: bash scaleup_v1/run.sh plan|test|p1|p2|p3|p4|eval|all   (inside screen; 'plan' = dry run with --plan, trains nothing)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."   # depth_memory_study/
PY=/home/jem/venvs/ml/bin/python; DATA=/home/jem/jem/data; STEP="${1:-}"; shift || true
case "$STEP" in plan|test|p1|p2|p3|p4|eval|all) ;; *) echo 'Usage: bash scaleup_v1/run.sh plan|test|p1|p2|p3|p4|eval|all'; exit 2;; esac
U=scaleup_v1; mkdir -p $U/logs; LOG="$U/logs/${STEP}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$LOG"; exec > >(tee -a "$LOG") 2>&1
echo "== $STEP $(date)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader || true; df -h /mnt/hdd0 | tail -1
MODE=--run; [ "$STEP" = plan ] && MODE=--plan
S5="0 4 42 56 104"; S10="1 2 3 5 7"; SALL="0 4 42 56 104 1 2 3 5 7"
V2="sdprot gatesd gatesd_smooth modprot"; V2K="sdprot gatesd modprot"; V3="modhist_s modhist_v"
sd()   { $PY -u compute_v1/sd_train.py --output $U/results_sd --data "$DATA" --datasets $1 --seeds $2 $MODE; }
aig()  { $PY -u compute_v1/aig_train.py --output $U/results_aig --data "$DATA" --datasets $1 --seeds $2 $MODE; }
r20()  { $PY -u depth_study.py --blocks-per-stage 3 --output $U/results_shallow_b3 --datasets $1 --seeds $2 --memory-read previous --data "$DATA" $3 $MODE; }
hist() { $PY -u compute_v1/history_variants.py --blocks-per-stage 3 --output $U/results_hist_b3 --data "$DATA" --datasets $1 --seeds $2 $MODE; }
v2()   { for s in $3; do for v in $2; do $PY -u compute_v2/skip_train.py --variant $v --output $U/results_$v --data "$DATA" --datasets $1 --seeds $s $MODE; done; done; }
v3()   { for s in $3; do for v in $2; do $PY -u compute_v3/skip_train_v3.py --variant $v --output $U/results_$v --data "$DATA" --datasets $1 --seeds $s $MODE; done; done; }
bnd32() { A=(--suite core --datasets $1 --batches 128 --seeds $S5 --memory-read previous --beta-param sigmoid --output $U/results_bounded --data "$DATA")
 $PY -u depth_memory_experiment.py --plan "${A[@]}" >/dev/null; $PY -u reuse_runs.py results_prev $U/results_bounded
 [ "$MODE" = --run ] && $PY -u depth_memory_experiment.py --run "${A[@]}" --workers 0 --resume --retry-failed || true; }
bnd110() { $PY -u depth_study.py --blocks-per-stage 18 --methods memory_learned --output $U/results_bounded_b18 --datasets cifar100 --seeds $S5 --memory-read previous --beta-param sigmoid --data "$DATA" $MODE; }
p1() { sd cifar100 "56 104"; aig cifar100 "56 104"; r20 cifar100 "56 104" ""; hist cifar100 "56 104"; v2 cifar100 "$V2" "56 104"; v3 cifar100 "$V3" "56 104"; }
p2() { v2 cifar100 "$V2K" "$S10"; v3 cifar100 "$V3" "$S10"; r20 cifar100 "$S10" "--methods resnet"; }
p3() { sd cifar10 "$S5"; aig cifar10 "$S5"; r20 cifar10 "$S5" ""; hist cifar10 "$S5"; v2 cifar10 "$V2" "$S5"; v3 cifar10 "$V3" "$S5"; bnd32 cifar10; }
p4() { bnd110; }
test_() { CUDA_VISIBLE_DEVICES="" $PY -u compute_v2/test_skip.py; CUDA_VISIBLE_DEVICES="" $PY -u compute_v3/test_v3.py; }
ev() {  # every evaluator skips runs it has already evaluated
 D="--datasets cifar10 cifar100"; E=$U/eval; mkdir -p $E
 [ -d $U/results_sd/runs ] && { $PY -u compute_v1/gate_eval.py --study $U/results_sd --output $U/results_gate_sd --data "$DATA" $D; $PY -u compute_v1/summarize_gate.py $U/results_gate_sd; }
 for v in $V2; do [ -d $U/results_$v/runs ] || continue
  $PY -u compute_v2/skip_eval.py --study $U/results_$v --output $E/$v --data "$DATA" $D --seeds $SALL
  [ $v = modprot ] || $PY -u compute_v1/gate_eval.py --study $U/results_$v --output $U/gate_all/$v --data "$DATA" $D --methods resnet; done
 for v in $V3; do [ -d $U/results_$v/runs ] && $PY -u compute_v3/skip_eval_v3.py --study $U/results_$v --output $E/$v --data "$DATA" $D --seeds $SALL; done
 # references (read-only roots): ResNet-32 core (+ seeds 1-7 from the pattern study), SD (pilot + new), ResNet-20 (pilot + new)
 $PY -u compute_v2/skip_eval.py --study results_prev --output $E/ref_resnet32 --data "$DATA" $D --seeds $S5
 $PY -u compute_v2/skip_eval.py --study results_pattern_prev --output $E/ref_resnet32_s10 --data "$DATA" --datasets cifar100 --seeds $S10
 $PY -u compute_v2/skip_eval.py --study compute_v1/results_sd --output $E/ref_sd_pilot --data "$DATA" $D --seeds $S5
 [ -d $U/results_sd/runs ] && $PY -u compute_v2/skip_eval.py --study $U/results_sd --output $E/ref_sd_new --data "$DATA" $D --seeds $S5
 $PY -u compute_v2/skip_eval.py --study compute_v1/results_shallow_b3 --output $E/ref_resnet20_pilot --data "$DATA" $D --seeds $SALL
 [ -d $U/results_shallow_b3/runs ] && $PY -u compute_v2/skip_eval.py --study $U/results_shallow_b3 --output $E/ref_resnet20_new --data "$DATA" $D --seeds $SALL
 true; }
case "$STEP" in
 plan) p1; p2; p3; p4 ;;
 test) test_ ;;
 p1) p1 ;; p2) p2 ;; p3) p3 ;; p4) p4 ;;
 eval) ev ;;
 all) test_; p1; ev; p2; ev; p3; ev; p4 ;;
esac
echo "== $STEP finished $(date)"
