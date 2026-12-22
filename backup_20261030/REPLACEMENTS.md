# Trained linear + memory replacements

## New execution sequence

1. Finish only the original **150 core runs**, recovering the stalled final evaluation where possible.
2. Fine-tune **110 new runs**: 80 replacements and 30 matched full-network controls.
3. Benchmark the trained replacement/control checkpoints and generate trade-off plots.

The additional fixed-coefficient sweep and old post-training skip evaluation are postponed. Original checkpoints, training formulas and `depth_memory_experiment.py` remain unchanged. This is a separate study under `replacement_results/`.

On server 119, inside screen:

```bash
cd /home/jem/experiments/depth_memory_study
bash run_pipeline.sh
```

`run_pipeline.sh` now forwards to `run_replacement_pipeline.sh`. Both names start this revised sequence. The old pipeline is preserved as `run_pipeline_legacy_sweep.sh` for reference; do not use it for the new experiment. The new launcher prints a log path, then writes directly to that file. View it with `tail -f PATH` from another terminal. Ctrl+A, D detaches screen; Ctrl+C once requests a stop. Restart the same command to resume. No unattended training was launched during installation.

## Recovery and cancellation

The prior run completed epoch 100 but did not finish final evaluation. Its old log does not identify the exact cause. `recover_core.py` imports the unchanged original script and applies runtime-only instrumentation: zero DataLoader worker subprocesses, one PyTorch CPU thread, evaluation start/end messages, periodic data progress, cancellation checks during evaluation, and a stack dump if data progress stops for ten minutes. This avoids the previous multiprocessing/thread arrangement but is not proof of the original root cause. It does not reset training or discard completed runs. Runtime overrides are logged; augmentation and sampling remain deterministic and unchanged.

During final evaluation, stopping may require repeating evaluation on resume. During training, the original periodic checkpoint interval applies. The core wrapper keeps the original script's hash so existing checkpoints remain valid. Replacement checkpoints use a separate combined code hash and reject changed implementations on resume.

## Architecture and positions

For current block input x, previous same-image memory M, and learned/fixed scalar coefficients:

```
M_new = (1 - eta) M + eta x
S = (1 - beta) x + beta M_new
replacement output = ReLU(A(x) + S)
```

A is a bias-free 1x1 convolution with C input and C output channels. Its weights start at zero. The two old 3x3 convolutions and their BatchNorm layers are physically removed at replaced blocks. The new branch contains no extra BN or internal activation; its output is linear in x. Other blocks, stage transitions, stem and classifier remain and are fine-tuned. Memory updates retain gradients. Stage resets are identical to the original architecture.

Distributed positions are chosen by equally spaced ranks among eligible blocks, retaining stage-entry blocks. Default 15-block backbone, human-readable numbering:

- 25% of 12 eligible blocks: **5, 10, 15**.
- 50%: **3, 5, 8, 10, 13, 15**.

No replaced blocks are adjacent in this default architecture. Exact zero-based indices are logged. This does not claim that adjacency is mathematically forbidden; it is the chosen experiment design.

## Variants and parents

| Variant | Replaced-block output | Starting checkpoint |
|---|---|---|
| memory_only | ReLU(S) | learnable-memory core |
| linear_plain | ReLU(A(x) + x) | standard ResNet core |
| linear_fixed | ReLU(A(x) + S), fixed eta=.5/beta=.5 | fixed-memory core |
| linear_learned | ReLU(A(x) + S), trainable eta/beta | learnable-memory core |
| full_plain | original full architecture | standard ResNet core |
| full_fixed | original full architecture | fixed-memory core |
| full_learned | original full architecture | learnable-memory core |

All three full controls receive the same fine-tuning budget. Memory-only is also fine-tuned with its replacement pattern, avoiding an unfair comparison with an unadapted skipped model. It uses learned memory, so no additional fixed-memory-only condition is implied.

There are two datasets, five paired seeds (0,4,42,56,104), and training batch 128 only. Four replacement variants × two fractions × two datasets × five seeds = **80**. Three full controls × two datasets × five seeds = **30**. Total **110 runs**. This is additional to the original 150 core runs, not part of the 650-run sweep schedule.

## Fine-tuning protocol

Each run starts from its corresponding parent's **best validation checkpoint**, not necessarily the final epoch. Parent run/config/path, selected parent epoch (in the source checkpoint), and SHA256 are traceable. Convolutional weights and BN running statistics are inherited. New linear weights start at zero. The optimizer is fresh SGD with momentum .9, weight decay .0005, no decay on learned scalar parameters. All remaining parameters are fine-tuned for **30 epochs**, LR **.01** with cosine decay, no warmup, FP32. Initial zero branches acquire gradients during training; they are not kept zero.

Use the original fixed validation split and CIFAR transforms. The same fine-tuning sample ordering/augmentation seed is paired across variants. Each run selects its best validation epoch from the 30 fine-tuning epochs, then evaluates the complete test set once. Test performance does not select variants or fractions. This establishes adaptation from trained checkpoints; it is not a from-scratch architecture comparison. Different parent families may have different starting accuracy. Full-network controls and same-seed comparisons help interpret that difference but do not eliminate every parent-training confound.

Completed runs resume by skipping; interrupted runs restore optimizer, weights, RNG and batch position. Failed runs require explicit retry, which the pipeline enables; recurring failures stop the pipeline instead of silently continuing into benchmarks. Use a new results directory when changing scientific settings or code after starting fine-tuning.

## Logs and analysis

Inherited diagnostics provide per-epoch loss/accuracy and coefficient trajectories, per-batch gradient L2, per-layer input/residual/shortcut/output statistics and gradients, and selected-checkpoint memory interventions (bypass, reset, freeze write, shuffle). At replacement blocks the reported residual tensor is the 1x1 linear output; for memory-only it is zero. Thus branch RMS and gradients expose whether the new linear transform is used. Each run logs full model structure and trainable parameter count. Memory interventions affect both full and replacement eligible blocks; early/middle/late defaults are not restricted to replaced positions. Treat them as whole-network history-reliance diagnostics.

`summary/runs.csv`, `groups.csv`, and `paired_accuracy.csv` distinguish replacement variants/fractions. The paired table reports accuracy differences against the same-family fine-tuned full control and against linear_plain at the same fraction/seed.

After all 110 runs complete, `benchmark_replacements.py` rebuilds the **trained replacement architecture** and loads its selected checkpoint. It applies no extra skipping. It measures:

- Model-only latency: batches 1 and 32, 20 warmups, 100 timed passes, synchronized device, median/mean/p95 and raw samples.
- Fixed synthetic inputs already on device; preprocessing and transfers excluded. Accuracy comes from the real test evaluation. Small timing differences need independent confirmation on an idle GPU.
- Conv/linear MACs (one multiply-accumulate counted as one MAC), parameter count, peak and extra CUDA allocated memory. Elementwise memory/BN/ReLU operations are included in latency but excluded from MACs.
- `cost_accuracy.csv`, grouped seed mean/SD, paired comparisons to linear_plain, and dataset/batch-specific accuracy-latency plots.

Memory remains input-specific across depth; it is not a persistent cross-image cache. Negative memory coefficients need not be convex mixtures. Neither numerical attenuation nor accuracy alone proves semantic forgetting or novelty.

## Other commands

```bash
# Preview counts, parent readiness; no training:
/home/jem/venvs/ml/bin/python train_replacements.py --plan --study results

# Resume only the original core:
/home/jem/venvs/ml/bin/python recover_core.py --output results --data /home/jem/jem/data

# Resume the replacement phase (refuses until all 150 core runs complete):
/home/jem/venvs/ml/bin/python train_replacements.py --run --study results --output replacement_results --retry-failed

# Refresh accuracy summaries:
/home/jem/venvs/ml/bin/python train_replacements.py --summarize --output replacement_results

# Final cost measurements and plots (requires complete replacement study):
/home/jem/venvs/ml/bin/python benchmark_replacements.py --output replacement_results

# Synthetic verification only:
/home/jem/venvs/ml/bin/python test_replacements.py
```
