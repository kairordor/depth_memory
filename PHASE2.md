# Phase 2: does stored feature memory tolerate less computation?

The original `depth_memory_experiment.py` is unchanged, including its source hash, formulas, training budget and checkpoint format. No training has been launched by installing this extension.

## One command for the sequence

On server 119, from a screen session:

```bash
cd /home/jem/experiments/depth_memory_study
bash run_pipeline.sh
```

This resumes and finishes the **full 650-run staged first phase**, checks that all planned runs have completed, then performs the efficiency evaluation and generates plots. It includes `--retry-failed` to recover the observed broken-pipe interruption from the latest valid checkpoint. Other failures still stop progression into phase 2; inspect the log before restarting. Scientific settings and training source are unchanged. Completed runs are skipped.

The launcher prints a timestamped log path. In another terminal, use `tail -f` on that path. Output goes directly to the log, avoiding the pipe-to-tee failure found in the prior run. Ctrl+C once requests the original trainer's safe checkpoint, then the pipeline exits without beginning phase 2. Resume with the same command. During phase 2, interruption may discard the current checkpoint's evaluation progress; finished checkpoint evaluations are skipped on restart. No training checkpoint is changed by evaluation.

The old `run_study.sh` remains unchanged for compatibility and does not automatically invoke phase 2. Use the new pipeline command for the complete sequence. Nothing has been attached to or typed into the existing screen sessions.

## Prespecified evaluation

Use best-validation checkpoints from the four core residual models: standard ResNet, two-skip averaging, memory-fixed eta=.5/beta=.5, and memory-learned. Across two datasets, five seeds and three training batches, this is **120 checkpoints**. Plain CNN and the additional coefficient-sweep settings are not evaluated for branch skipping. Selecting only the predefined fixed setting avoids choosing an efficiency model based on test results.

Evaluate one shared 0% baseline, plus 25% and 50% skipping under BOTH **late-only** and **evenly distributed** patterns. Late-only skips the last eligible blocks across depth. Distributed skipping selects evenly spaced ranks in the eligible-block list: rank ceil(j*N/k), for j=1..k, where N is the number eligible and k the number to skip (ranks start at 1). This rule applies to other supported depths too; it does not hard-code particular block numbers. Stage-entry blocks always execute, including their projections. Round branch counts to the nearest integer (half up), and log the exact indices. At the default 15-block architecture, 12 blocks are eligible: skip 0, 3, or 6 branches. All compared models use identical positions for each pattern. Using human-readable blocks 1–15: late 25% = [13,14,15]; late 50% = [9,10,12,13,14,15]; distributed 25% = [5,10,15]; distributed 50% = [3,5,8,10,13,15]. Stage entries 1,6,11 stay active. Distributed gaps are as even as eligible integer positions allow. Logs use zero-based indices. There are five accuracy conditions per checkpoint and two inference batch sizes: 10 timing conditions per checkpoint, 1,200 across 120 checkpoints. Training run count is unchanged.

At a skipped memory block:

```
M_new = (1-eta)*M + eta*x
S = (1-beta)*x + beta*M_new
x_new = ReLU(S)
```

Neither residual convolution nor its BatchNorm executes. The memory update/read still executes. Standard ResNet uses ReLU(x); two-skip uses ReLU((x+previous)/2), retaining its historical state update. The full-model condition uses the original unmodified forward implementation.

This is **post-training perturbation**, not a newly trained efficient model or learned skipping policy. It answers whether historical state supports accuracy retention when computation is removed. Negative results can also reflect a mismatch with training. A retrained block-skipping version would be a later, separate experiment.

## Accuracy, cost and outputs

- Accuracy/loss and per-example predictions on the complete official test split, for every fixed skip condition; no condition is selected by test accuracy. Accuracy evaluation uses batch 128 for all conditions. The inference batches below affect timing only, under evaluation-mode BN.
- Inference latency at batch 1 and 32: 20 warmups, 100 timed forward passes, synchronized GPU timing using host wall clock. Inputs are already on the device; preprocessing, host/device transfer and data loading are excluded. Log raw timing samples, median/mean/p95, throughput, device/software information, CPU thread count and checkpoint SHA256. This is model-only latency, not end-to-end application latency.
- Convolution/linear multiply-accumulate counts measured by hooks on operations actually executed. One MAC is one multiply-accumulate, not one FLOP. Elementwise memory operations, BN and ReLU are excluded from this analytical count but included in timing.
- CUDA peak allocated bytes and incremental peak above model/input allocation. These are PyTorch allocated-memory statistics, not total GPU resident usage. Full parameter storage is retained: skipping reduces executed operations, not model-file size. CPU memory is not estimated.
- Same-seed comparisons against ResNet include absolute accuracy difference and difference in accuracy degradation from each model's full inference. Mean and sample SD across completed seeds are exported.

Outputs in `efficiency_results`: `conditions.csv`, `groups.csv`, `paired_vs_resnet.csv`, `paired_distributed_vs_late.csv`, accuracy-versus-latency plots and accuracy-retention plots. Per checkpoint: `runs/<run_id>/result.json` with raw timing samples and predictions CSVs for each skip fraction. Incomplete seed groups are labeled by their count; do not interpret zero-length single-seed error bars as zero uncertainty.

Run the benchmark while other GPU workloads are idle. The evaluator locks the study against this project's training runner, but cannot control unrelated GPU workloads. Fixed timing order and operating temperature may affect small differences; confirm promising latency results with independent repetitions/order randomization before publication.

## Manual commands

```bash
# Only check readiness; never trains or imports Torch:
/home/jem/venvs/ml/bin/python evaluate_efficiency.py --study results --check-ready

# Run or resume phase 2 after phase 1 has finished:
/home/jem/venvs/ml/bin/python evaluate_efficiency.py --study results --output efficiency_results

# Synthetic tests; no CIFAR download or training:
/home/jem/venvs/ml/bin/python test_efficiency.py
```

The gate reconstructs the accepted default staged design (both datasets, seeds 0/4/42/56/104, training batches 16/32/128, default coefficient grid), using architecture and training settings saved in `study.json`. A custom seed/grid protocol needs an explicitly revised gate. `--allow-partial` exists for deliberate exploratory evaluations, but the pipeline never uses it. Changes to timing settings, split, sample count or evaluation source require a different output directory. Checkpoint changes are also detected.

## Interpreting skip location

The two patterns control the number of skipped eligible branches, not necessarily real latency or every possible cost. Measured MACs and latency are exported for both. `paired_distributed_vs_late.csv` compares the same checkpoint and fraction directly: positive accuracy difference means distributed skipping preserved more accuracy. The plotted curves and grouped seed statistics keep patterns separate and share the same unskipped baseline. The comparison is prespecified; do not select the winning pattern on test results and describe it as a separately validated choice. Any completed outputs from an older evaluation script should be retained in their original directory; use a new output directory after protocol changes.
