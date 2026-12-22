# Depth-wise memory in CIFAR CNNs

> **Nov 25: all memory results below read the updated memory M_l (effective read beta*(1-eta)). The M_l-1 rerun is in PHASE4.md.**

**Updated October 30:** phase 3 (TOST, linear-only replacements, idle re-benchmark, fixed learned-pattern study, ResNet-62/110 depth scaling) is prepared, not launched. Use `bash run_next_pipeline.sh`; see `PHASE3.md`.

**Updated October 21:** the active pipeline now finishes the 150 core runs, then trains linear-plus-memory replacements with matched controls (110 runs). The large coefficient sweep and old skip-only phase are postponed. Use `bash run_pipeline.sh`; see `REPLACEMENTS.md` for the current protocol. Older commands below describe the original study.

This package prepares experiments; installation and verification do not start CIFAR training. Main file: `depth_memory_experiment.py`. Server: `jem@133.78.184.119`, directory `/home/jem/experiments/depth_memory_study`. Python: `/home/jem/venvs/ml/bin/python` (PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121).

## Exact hypothesis and equations

Test whether a separate, differentiable state carried across blocks helps classification and changes use of earlier activations. The state lives within ONE image's forward pass. It is not a cache across training examples or batches.

At an eligible block, x is its current input, F(x) is its two-convolution residual branch, and M is previous memory:

```
M_new = (1 - eta) M + eta x
S     = (1 - beta) x + beta M_new
      = x + beta (1 - eta) (M - x)
x_new = ReLU(F(x) + S)
```

Eta is the write/update rate; beta is the strength of reading memory into the shortcut. They are distinct from the earlier 1+2 normalization alpha. Fixed eta is swept in [0,1], beta in [-1,1]. Learned eta=sigmoid(raw_eta), beta=tanh(raw_beta), with separate scalars per eligible block. All models use residual coefficient gamma=1; this experiment does not adaptively normalize residual-plus-shortcut variance.

Each stage begins with a standard ResNet block using P(x), identity or stride-2 1x1 convolution plus BN. Initialize that stage's memory with its projected INPUT P(x), not its output. Discard previous-stage memory. This puts history in the right coordinates without adding a separate learned memory projection. Consequently this study tests memory WITHIN each resolution stage, not uninterrupted memory across the whole network. Gradients flow through the memory path; it is never detached.

For fixed coefficients, or learned scalars viewed as fixed in the input Jacobian, write q=beta(1-eta). Before the output ReLU:

```
partial preactivation / partial x = J_F + (1-q) I
partial preactivation / partial M = q I
partial M_new / partial x = eta I
partial M_new / partial M = (1-eta) I
```

The output ReLU multiplies the first two Jacobians by its activity mask. Full backprop also includes the memory path through subsequent blocks. It is not simply a sum of independent skip identities. Partial derivatives of preactivation with respect to beta and eta are `(1-eta)(M-x)` and `beta(x-M)` respectively; raw scalar gradients include the tanh/sigmoid derivatives. With constant eta, old memory contributions decay geometrically by `(1-eta)` per update. With varying eta, the retention factor is the product of subsequent `(1-eta_l)` factors.

At a single block only q determines the read mixture, so different beta/eta pairs can look identical locally. Eta also changes future memory; interpret both the trajectories and interventions, rather than claiming independent effects from one block's readout.

## Models and fair comparisons

1. **plain**: same stem, stage widths, convolution branches and classifier, but output=ReLU(F(x)), no shortcut projections.
2. **resnet**: standard post-add ReLU CIFAR residual blocks with projected stage transitions.
3. **two_skip**: equal averaging of current input and preceding block input, with aligned projected history at transitions. Stage-entry blocks remain standard ResNet.
4. **memory_fixed**: equations above; core comparison eta=.5, beta=.5.
5. **memory_learned**: per-block eta initialized .5 and beta .1. The small nonzero beta avoids cutting off eta's immediate task gradient at initialization.

Default backbone is CIFAR ResNet-32: 5 residual blocks per stage, 15 residual blocks total, widths 16/32/64. To use approximately the proposed 30-block example, pass `--blocks-per-stage 10` for ResNet-62 and a NEW results directory. The plain model has the same main convolutional path but fewer parameters because it omits shortcut projections; exact parameter counts are logged. Initialization of shared convolution/classifier tensors is matched by seed and module name across variants. Fixed-memory and standard ResNet have the same trainable parameter count. Learned memory adds two scalars per non-entry block.

## Accepted staged design

- Datasets: CIFAR-10 and CIFAR-100.
- Seeds: 0, 4, 42, 56, 104.
- Core: five models × three training batches (16,32,128) × two datasets × five seeds = **150 runs**.
- Sweep: batch 128 only. Eta = .1,.3,.5,.7,.9. Beta = -.9,-.7,-.5,-.3,-.1,0,.1,.3,.5,.7,.9.
- At beta=0, eta cannot affect the classifier; one eta=.5 control avoids redundant runs. Thus 51 fixed settings × two datasets × five seeds = **510 sweep runs**.
- Ten sweep runs overlap the fixed core setting and are skipped by run ID. Total unique staged runs: **650**, each 100 epochs by default.

This is still a large study. Run core first, inspect stability and mechanisms, then start the sweep. There is no automatic selection-and-retraining stage: the core fixed setting is predeclared, not the sweep winner. A chosen sweep setting can be confirmed later using independent seeds. The code supports eta=0/1 and beta=-1/1 for fixed controls, but these boundaries are not in the default grid.

## Training and validation

SGD momentum .9, weight decay .0005 (none on learned scalar parameters), initial LR .1, cosine epoch schedule, FP32. Random padded crop and horizontal flip. Five thousand class-stratified training images form the same validation split for all seeds and methods; 45,000 remain for training. The official test split is evaluated at the best validation epoch after each run. Hyperparameter suggestions use validation accuracy, never test accuracy. Since every candidate's test result is exported for later analysis, do not use those test results to choose the winning configuration.

All training batches use the same LR and epoch budget. Therefore updates per epoch differ, and BatchNorm statistics also differ. This tests the combined effect of batch size under this controlled schedule, not a pure batch-size mechanism. A subsequent equal-update-budget or LR-tuned comparison may be needed. Evaluation batch is always 128; BN uses running statistics. The final short training batch is kept.

## What is logged

Each run has configuration, exact formulas, source SHA256, runtime versions, full model structure and parameter counts; per-epoch accuracy/loss/LR; per-batch gradient L2, loss, accuracy and compute time; every epoch's eta/beta values; best-validation and resumable latest checkpoints. Runtime timings exclude some loader wait time in the per-batch field; total elapsed time includes diagnostics.

Behavior probes run on the same 512 validation examples after epoch 1, every 10 epochs, the last epoch, and the selected checkpoint. Per-block CSVs include:

- Input/residual/shortcut/output means, variances, RMS and output zero fractions.
- Residual-versus-shortcut cosine; shortcut-versus-input relative change.
- Memory/input cosine and linear CKA of spatially pooled features. CKA is computed per evaluation batch and the reported block statistic is its sample-weighted mean, not dataset-wide CKA.
- Memory update magnitude, old/new norm ratio, elementwise magnitude increases/decreases and sign flips.
- ReLU activity introduced/removed by adding the shortcut relative to the residual branch alone, plus retained active/inactive fractions.
- Gradients of mean cross entropy with respect to block inputs and memory tensors on a fixed 32-example validation batch in evaluation mode, and raw scalar gradients.

At the best-validation checkpoint, interventions use a fixed 1,024-example validation subset, at early/middle/late eligible blocks and at all eligible blocks:

- **bypass_read**: beta=0; still write memory.
- **reset**: replace incoming memory with current x; removes historical state.
- **freeze_write**: eta=0; read old memory.
- **shuffle**: roll memory across images within the same evaluation batch.

Export paired baseline/intervened per-example labels, predictions, losses and true-class probabilities, plus accuracy/loss changes and prediction-flip rates. These are perturbation tests, not retrained ablation models. A drop supports functional reliance on the state, but distribution shift can also cause drops. Reset/bypass/freeze complement the harsher shuffle test.

**Important scope:** post-ReLU inputs and convex EMA memory are nonnegative, so memory sign-flip rates should normally be zero. A negative update can reduce old values, but is not signed feature deletion. Beta<0 extrapolates away from memory and can make the shortcut negative. Neither magnitude reduction, CKA nor a mask change proves semantic forgetting or storage of a named concept. Evidence for useful historical memory requires both performance comparisons and sensitivity to history interventions. For stronger claims, add retained-history-age interventions, stagewise linear probes, and retrained no-history/matched-capacity ablations in a follow-up study. This package does not claim architectural novelty has been established.

## Start in screen (server 119)

From your computer:

```bash
ssh jem@133.78.184.119
cd /home/jem/experiments/depth_memory_study
screen -S depth-memory
bash run_study.sh core
```

Detach with **Ctrl+A**, then **D**. Reattach with `screen -r depth-memory`; list sessions with `screen -ls`. Closing your SSH connection after detaching leaves the experiment running.

After core completes, inside screen:

```bash
bash run_study.sh sweep
```

Or run the entire staged study in one command: `bash run_study.sh staged`. The launcher uses the existing ml environment, requests CIFAR download only if needed into `/home/jem/jem/data`, enables resume, and keeps timestamped console logs. It is sequential: one run at a time on the selected GPU.

## Stop and resume

Press **Ctrl+C once** in the screen session. SIGINT/SIGTERM request a checkpoint at the next safe batch boundary. Restart using the SAME command. Completed runs are skipped; an interrupted run restores model, optimizer/momentum, epoch, batch position, RNG state, and deterministic augmentation/order. A hard crash may lose at most the updates since the last checkpoint (default 100 batches). If interrupted during final evaluation, resume repeats final evaluation. Do not edit the script or change scientific settings in the middle of a study: checkpoint source hashes reject mismatches. Use another output directory for modified studies.

Failed runs are skipped until you explicitly request retry after resolving the cause:

```bash
bash run_study.sh core --retry-failed
```

Inspect `runs/<run_id>/status.json` for error tracebacks. Do not pass `--retry-failed` automatically without checking nonfinite losses or other causes. Resume is bitwise tested on synthetic CPU data; cross-device, version-changing, or hardware-changing bitwise reproducibility is not promised.

## Other commands

```bash
# Inspect all planned settings without importing Torch or training:
/home/jem/venvs/ml/bin/python depth_memory_experiment.py --plan --suite staged --output plan_preview

# Synthetic verification only, no dataset downloads:
/home/jem/venvs/ml/bin/python test_depth_memory.py

# Regenerate tables from completed results:
/home/jem/venvs/ml/bin/python depth_memory_experiment.py --summarize --output results

# First real core run only, then resume later:
bash run_study.sh core --max-runs 1

# Separate 30-block study, same staged protocol:
bash run_study.sh staged --blocks-per-stage 10 --output results_30blocks
```

`summary/runs.csv` contains per-seed results; `groups.csv` gives mean and sample SD; `paired_vs_resnet.csv` gives same-seed differences; `validation_selected_fixed.json` gives provisional validation-based choices. These summaries regenerate after each run. A small incomplete group is not a five-seed conclusion. A study-directory lock prevents simultaneous writers; use separate output directories for independent simultaneous studies. Invocation manifests preserve every requested run list even when the current plan is updated from core to sweep.

To copy the code to your computer (run locally):

```bash
scp -r jem@133.78.184.119:/home/jem/experiments/depth_memory_study ./depth_memory_study
```

After training, that command also downloads checkpoints, potentially many GB. To retrieve only analysis artifacts, copy the `results/summary` directory first; per-layer diagnostics are under individual run directories.

## Generate graphs

The existing server environment also has matplotlib. After any runs complete:

```bash
/home/jem/venvs/ml/bin/python plot_results.py --output results
```

This refreshes tables and creates PNGs under `results/plots`: core accuracy versus training batch (mean ± sample SD of completed seeds), validation sweep heatmaps, each run's learning curves, per-block branch RMS and activation changes, memory behavior, coefficient trajectories, and intervention effects. Missing sweep cells remain blank. Single-seed groups have no estimated SD; plotting uses zero-length error bars for them, so check `groups.csv` seed counts. These plots are analysis outputs, not additional experiments.

## Added second phase

See `PHASE2.md`. The new `run_pipeline.sh` resumes/completes the original staged study and then automatically runs `evaluate_efficiency.py` on its core residual checkpoints. The training Python file is unchanged. This phase tests feature reuse by actually skipping 25%/50% of eligible residual branches, with accuracy, measured latency, MACs, allocated GPU memory, paired tables and graphs. Use the new pipeline command to chain both phases; the original launcher remains standalone.

Phase 2 now compares **late-only and evenly distributed** skipping at both 25% and 50%, with one shared full-inference baseline. Per-pattern metrics and paired location comparisons are included; see `PHASE2.md` for exact selection rules.
