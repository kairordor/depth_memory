# scaleup_v1 — confirmatory scale-up of every history experiment (Parts II–III + bounded read)

Written Dec 22 2026 (Claude, jem's request: "do everything", incl. bounded read at ResNet-110) **before any scale-up training**.
New folder only. Every trainer/evaluator is the existing, unchanged code (compute_v1, compute_v2, compute_v3, depth_study.py,
depth_memory_experiment.py); only `--datasets`/`--seeds` differ. Earlier results roots are read-only references; the final analysis pools
earlier seeds (0 4 42, CIFAR-100) with the new ones, paired by seed.

## Why
Part I (memory as the skip connection) is already at 5 seeds × 2 datasets. Everything after it (stochastic depth ± memory, ConvNet-AIG, ResNet-20 +
history, compute_v2 training-to-skip, compute_v3 router + history) is at 3 seeds on CIFAR-100 only (95 % CI half-width ≈ 1–2 pp).
Goal: answer "does depth history help accuracy or computation?" with (i) 5 seeds everywhere, (ii) 10 seeds on the decisive compute contrasts
(enough for equivalence tests at ±1 pp), (iii) a CIFAR-10 replication, (iv) the bounded read at ResNet-110 (prediction O6).

## Phases (each resumes; run in this order so partial results are usable)
| Phase | What | Datasets / seeds | Runs |
|---|---|---|---|
| p1 | SD × {ResNet, Mem-F, Mem-L}; ConvNet-AIG; ResNet-20 × {ResNet, Mem-F, Mem-L}; LM-ResNet, Momentum; compute_v2 × 4; compute_v3 × 2 | C100 / 56 104 | 30 |
| p2 | compute_v2 SD-prot, Gate-SD, MoD-prot; compute_v3 modhist_s, modhist_v; ResNet-20 ResNet (reference) | C100 / 1 2 3 5 7 | 30 |
| p3 | all of p1 + bounded read (ResNet-32, Mem-learned sigmoid; other 4 models reused by symlink from results_prev) | C10 / 0 4 42 56 104 | 80 |
| p4 | bounded read at ResNet-110 (Mem-learned sigmoid; ResNet / tanh references = results_depth_b18_prev) | C100 / 0 4 42 56 104 | 5 |
Seeds 1 2 3 5 7 are chosen because ResNet-32 references at those seeds already exist (results_pattern_prev). ≈ 145 runs, ≈ 5.5 days.

## Evaluation (`run.sh eval`, after every phase; skips finished work)
gate-sd (compute_v1 gate_eval) on the new SD roots; compute_v2 skip_eval on the new compute_v2 roots and on references (results_prev, results_pattern_prev,
compute_v1/results_sd + new SD root, compute_v1/results_shallow_b3 + new ResNet-20 root); compute_v1 gate_eval (all-block protocol) on new SD-prot/Gate-SD/smooth;
compute_v3 skip_eval_v3 on the new router + history roots. Same split as before (calibration val[:2500], evaluation val[2500:], test not used for skipping).

## Pre-registered contrasts (final analysis, paired by seed, per dataset; Holm within each family)
- **H1 history as skip signal**: Gate-SD pgate − SD-prot prand; Gate-SD pgate − SD-prot pgate; ResNet+SD gate − random (gate-sd), at p = .3625 (compute_v2) / .25 (gate-sd).
- **H2 history adds to a learned router (primary of compute_v3)**: modhist_v pgate − modprot pgate, modhist_s pgate − modprot pgate, p = .3625.
  With 10 seeds on CIFAR-100 also TOST at ±1 pp (equivalent if the 90 % CI lies inside ±1 pp).
- **H3 learned router vs history gate**: modprot pgate − Gate-SD pgate, p = .3625.
- **H4 memory makes SD skipping cheaper**: drop(memory+SD) − drop(ResNet+SD), EMA p .25/.5, lesion/distributed 25/50 %.
- **H5 history replaces depth**: each ResNet-20 variant − ResNet-20, and − ResNet-32 (TOST ±0.5 pp as in Part I).
- **H6 best accuracy per MAC without a learned router vs ResNet-20**: SD-prot lesion-rank 50 % − ResNet-20 full (TOST ±1 pp).
- **H7 bounded read**: bounded − ResNet and bounded − tanh (accuracy, NLL) at ResNet-32 (C10, C100) and ResNet-110 (C100); ResNet-110 NLL and logit scale.
Pilot (3-seed) results are not re-tested separately; reported numbers will be the pooled 5/10-seed ones, with the pilot values beside them.

## Run
`bash scaleup_v1/run.sh all` in screen `depth-scaleup` (test -> p1 -> eval -> p2 -> eval -> p3 -> eval -> p4). Steps alone: `plan|p1|p2|p3|p4|eval`.
Stop: one Ctrl+C in the screen; rerun the same command to resume.
