# Phase 3 (October 30): after the core + replacement results

Pre-change copies of every script and doc are in `backup_20261030/`. Original `depth_memory_experiment.py`
is unchanged, so the core checkpoints and hashes stay valid. Nothing was launched.

## What phase 2 showed

- Core: memory_fixed/memory_learned are within ±0.3pp of ResNet everywhere (seed SD 0.2–0.8). Plain collapses at small batch.
- Interventions: models depend on memory (all-block bypass −11 to −48pp, shuffle ≫ bypass), but that is co-adaptation, not a gain.
- Learned coefficients converge on the same pattern for every seed; CIFAR-100 stage 3 goes to eta→0, beta→−1, i.e. S ≈ 2x − M.
- Replacements: memory variants are within ±0.3pp of linear_plain and about 1.9× slower at equal MACs (unfused elementwise ops; shared GPU).

## New pieces

| Step | Script | Runs | What it answers |
|---|---|---|---|
| tost | `analyze_equivalence.py` | CPU | Paired TOST, ±0.5pp margin, 90% CI: "equivalent / different / inconclusive" instead of "not significant" |
| linear_only | `train_replacements.py` (new variant) | 20 × 30 ep | Replaced block = ReLU(A(x)), **no shortcut**. Is the shortcut needed at all once a block is linearised? |
| benchmark | `benchmark_replacements.py --tag idle` | 130 ckpts | Fresh latency for all 130 checkpoints in one session; writes `benchmark_idle.json`, `summary/idle/` |
| pattern | `pattern_study.py` | 20 × 100 ep | Learned pattern as a fixed design, new seeds 1,2,3,5,7: resnet, memory_learned, memory_pattern, memory_pattern_stage3 |
| depth | `depth_study.py` | 2 × 15 × 100 ep | ResNet-62 / ResNet-110 (blocks_per_stage 10 / 18), CIFAR-100: resnet, memory_fixed, memory_learned |
| final | `analyze_equivalence.py --extra …` | CPU | TOST across all studies → `analysis/equivalence_all.csv` |

Details:

- **linear_only**: parent = standard ResNet core. A is identity-initialised (dirac), not zero: without a shortcut, A=0 gives
  ReLU(0), no output and no gradient. Identity start reproduces linear_plain's starting function (block input is post-ReLU).
  The 110 completed run IDs are unchanged and get skipped.
- **pattern**: per-block (eta, beta) = seed mean of the core CIFAR-100 memory_learned b128 runs, rounded to 2dp, recorded in each
  config. Coefficients **ramp linearly** from the learned init (eta .5, beta .1) to the pattern over 20 epochs (`--ramp-epochs`),
  then stay fixed. Without the ramp the model stays at chance: S≈2x−M doubles activation RMS every final-stage block
  (RMS 10 vs 2 for ResNet at init). 20 epochs matches the learned runs, whose stage-3 beta turns negative around epoch 5 and nears −1 by 20–30.
  stage3 variant: pattern in the last stage only; elsewhere beta=0, so outputs before the last stage are identical to ResNet (tested).
- **depth**: unchanged core training (LR .1 cosine, batch 128, 100 epochs). One results root per depth.
- Old `benchmark.json` files are kept. Running `benchmark_replacements.py` without `--tag` now fails on them on purpose,
  because the training-code hash changed.

## Running

Inside screen on server 119:

```bash
cd /home/jem/experiments/depth_memory_study
bash run_next_pipeline.sh            # all steps in order; each resumes
bash run_next_pipeline.sh pattern    # or one step: tost|linear_only|benchmark|pattern|depth|final
```

The log path is printed; `tail -f` it. Ctrl+C once stops at a safe boundary; rerun the same command to resume.
Before `benchmark`, check `nvidia-smi`: latency needs an idle GPU (masaki08's SRGAN job was running on Oct 30).
Rough wall time on an idle RTX 2060: linear_only ~3–4h, pattern ~12–15h, depth b10 ~18h, b18 ~30h. Longer while the GPU is shared.

Checks run Oct 30: `test_replacements.py` pass (130-run plan, identity init, resume, benchmark); pattern model coefficients/limits;
plan previews (20 pattern, 15 per depth); 1-epoch GPU smoke runs for pattern and depth (ResNet-110) in /tmp, deleted afterwards.

## How to read the outcomes

- Depth: if memory ≥ +0.5pp over ResNet at 62/110 and TOST says "different", depth is where memory matters → extend to CIFAR-10 / more seeds.
  If still equivalent, the accuracy hypothesis is done; write up as a null result plus mechanism.
- Pattern: memory_pattern ≈ memory_learned means the structure, not learnability, carries the effect. If both ≈ resnet, the
  pattern is a reparameterisation that the network absorbs.
- linear_only far below linear_plain = the shortcut is what keeps linearised blocks usable; memory vs plain shortcut makes little difference.
