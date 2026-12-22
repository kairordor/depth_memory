# compute_v1 — can depth history reduce computation? (pilot approved by jem Dec 17; see 'Pilot' section)

Written 2026-12-17 (Claude, jem's request: "test all three"). Becomes frozen when jem approves it.
New folder; no finished results folder is written. Imports `depth_memory_experiment.py` unchanged.
Memory runs use the corrected read (`--memory-read previous`, M_{l-1}), as in phase 4.

## Question

Not "does memory raise accuracy" (phases 1–4: no). Instead: does layer-wise history let the network
**do less work** at the same accuracy, either as a *signal* for which blocks to skip per image (A),
as a *substitute* for blocks skipped by a network trained to skip (B), or as a *replacement for depth* (C)?

What is already known from our data (must be reported, it points the other way):
trained 1×1 replacements with memory are never better than without (CIFAR-100 50%: −1.0 to −1.8 pp),
and memory costs ~1.7–1.9× latency at batch 1 at equal MACs (unfused elementwise ops).

## A. History-gated per-image block skipping (no training)

- Checkpoints: `results_prev` best-validation, batch 128; resnet, memory_fixed (.5/.5), memory_learned; CIFAR-10/100; seeds 0 4 42 56 104 → 30.
- At eligible block l, before the branch runs, the gate scores the image:
  `ema` = ‖x_l − E_{l−1}‖/‖x_l‖ (shadow EMA, η=.5, of block inputs; reset to projected stage-entry input — computable for ResNet too),
  `prev` = ‖x_l − x_{l−1}‖/‖x_l‖. Skip if score < τ_l(p). Hypothesis: a small change in the input signals that the block adds little.
- Skipped block: out = ReLU(S_l), memory still written (phase-2 semantics); stage entries never skipped.
- τ_l(p) = p-quantile on validation[:2500], **calibrated sequentially** (earlier blocks already gated); p = 0.10, 0.25, 0.50.
  Evaluation on validation[2500:] (2500 images). Test only when jem says so.
- Controls: `random` = per-image Bernoulli at the gate's *realized* per-block rate, 3 realizations (same MACs);
  `oracle` = ‖F(x_l)‖/‖x_l‖ (needs the branch; reference, saves nothing); static `late` / `distributed` 25 %/50 %.
- **Primary**: gate − matched random accuracy, same checkpoint, paired over 5 seeds; 2 gates × 3 p × 2 datasets × 3 methods = 36 contrasts, Holm.
- Secondary: drop(memory) − drop(ResNet) at each condition (is history more useful as a signal in memory models?); conv/linear MACs; batch-1 latency
  with real skipping (secondary only: GPU is shared; the per-block decision needs a host sync, so it may be slower than full).
- Reading: gate > random (Holm) in most cells → history is a usable skip signal. Absolute drops are expected to be large: the models were not trained to skip (→ B).

## B. Train to skip: stochastic depth ± memory

- `sd_train.py`: core protocol (100 ep, SGD .1 cosine, wd 5e-4, batch 128, best validation epoch, test at that epoch) plus per-sample
  stochastic depth on eligible blocks, linear survival 1 → p_L = .5 (Huang et al. 2016), inverted scaling, dropped sample = ReLU(S_l), memory still written.
- resnet, memory_fixed, memory_learned × CIFAR-10/100 × 5 seeds = **30 runs**.
- After training: protocol A on the SD checkpoints (`results_gate_sd`).
- **Primary**: drop(memory+SD) − drop(ResNet+SD) under distributed 25/50 % and the `ema` gate at p .25/.50 (paired by seed).
  Also: full accuracy SD vs core (cost of SD), drop(SD) − drop(core) per method.
- Reading: memory helps compute only if memory+SD keeps more accuracy than ResNet+SD at equal MACs **and** the latency cost does not eat the saving.

## C. Depth for memory: ResNet-20 (3 blocks per stage)

- Unchanged `depth_study.py --blocks-per-stage 3`: resnet, memory_fixed, memory_learned × CIFAR-10/100 × 5 seeds = **30 runs**.
- Compared with ResNet-32 ResNet from `results_prev` (same seeds) → depth curve 20 / 32 / 62 (ResNet-62 CIFAR-100 already exists).
- **Primary**: ResNet-20+memory − ResNet-20 (gain at low depth); ResNet-20+memory − ResNet-32 ResNet, TOST ±0.5 pp (does memory replace 12 blocks?).
  Test accuracy at the best-validation epoch, as in all depth-study TOST tables; validation reported beside it. MACs/params in `summary/macs.csv`.
- LM-ResNet (Lu et al. 2018) claims >50 % depth compression at similar accuracy with a closely related block; C is a multi-seed check of that claim.

## Pilot scope and prior/SOTA baselines (jem, Dec 17 ~16:00: "compare previous and state of the art methods ... then scale up depending on results")

- A: all 30 checkpoints as above, plus two prior static baselines ranked on validation[:2500] only (`rankings()` in gate_eval.py):
  `simrank` (ShortGPT / Flash-Unified style: mean cosine(x_l, out_l), most identity-like blocks skipped first) and
  `lesionrank` (Veit et al. 2016 lesion: single-block calibration drop, smallest first), 25 % / 50 %.
- B pilot: CIFAR-100, seeds 0 4 42: SD × {resnet, memory_fixed, memory_learned} (9 runs) + **ConvNet-AIG** (Veit & Belongie 2018) on ResNet-32,
  target rate 0.7 (≈ mean SD survival 0.73), loss weight 2, Gumbel hard ST, argmax at eval (`aig_train.py`, 3 runs, root `results_aig`).
- C pilot: CIFAR-100, seeds 0 4 42: ResNet-20 {resnet, memory_fixed, memory_learned} (9 runs) + **LM-ResNet** (Lu et al. 2018, k init U[−0.1,0], free)
  and **Momentum ResNet** (Sander et al. 2021, γ 0.9) (`history_variants.py`, 6 runs, root `results_hist_b3`).
- Launch: `bash compute_v1/run.sh gate | pilot-b | pilot-c`. Scale-up (CIFAR-10, seeds 56 104) reuses the same roots and code; decided by jem after the pilot.
- Pilot reading: 3 seeds detect only large effects; differences < ~0.5 pp are "unresolved", not "equivalent".
- Checks: `test_setup.py` ALL PASS after adding rankings; `test_baselines.py` (LM k=0, Momentum γ=0, AIG all-open each reduce exactly to ResNet;
  Momentum = hand-written recursion; AIG target loss only in training CE) ALL PASS; GPU 1-epoch smoke runs of all three trainers OK (scratchpad).
  Disclosure: the GPU smoke check of A saw one more checkpoint (cifar100 memory_learned s0); no choice was changed after it.

## Prior work (Dec 17 search; to be extended before writing)

| Idea | Closest prior work | Novelty |
|---|---|---|
| A | SkipNet, ConvNet-AIG, BlockDrop (learned gates); training-free similarity-based layer skipping in LLMs (Flash-Unified, CLaSp, dynamic layer selection) | Training-free, history (EMA) based per-image gate in CNNs not found; moderate, if it works |
| B | Stochastic depth, LayerDrop, Korol et al. 2025 (SD for adaptive inference) | Memory as substitute for dropped blocks not found; incremental |
| C | LM-ResNet (>50 % compression claim), Momentum ResNets | Not novel; value = controlled multi-seed replication |

## Commands (inside screen, from `~/experiments/depth_memory_study`)

```bash
screen -dmS depth-compute-gate    bash -c 'cd ~/experiments/depth_memory_study && bash compute_v1/run.sh gate; exec bash'      # A, ~30 min
screen -dmS depth-compute-sd      bash -c 'cd ~/experiments/depth_memory_study && bash compute_v1/run.sh sd; exec bash'        # B training, ~25-35 h
screen -dmS depth-compute-shallow bash -c 'cd ~/experiments/depth_memory_study && bash compute_v1/run.sh shallow; exec bash'   # C, ~17-22 h
# after B finishes:
screen -dmS depth-compute-gatesd  bash -c 'cd ~/experiments/depth_memory_study && bash compute_v1/run.sh gate-sd && bash compute_v1/run.sh summarize; exec bash'
```
Times assume the GPU shared as now (another user's GAN job). Disk: ~13 MB per run. `depth_study.py --run` adds `--retry-failed` itself
(existing behaviour); `sd_train.py` does not. Stop: Ctrl+C once.

## Checks done (Dec 17)

- `compute_v1/test_setup.py` (CPU, synthetic): masked forward = model forward exactly (all methods, both reads); skip = phase-2 `skip_blocks`
  exactly; MAC counts = phase-2 hooks; sequential calibration gives rate p at every block; SD model in eval = original exactly, train with survival 1 = original;
  plans: B 30 new run IDs, C 30 runs. ALL PASS.
- Real checkpoint: stored validation accuracy reproduced (70.40 = 70.40). A pipeline check on 3 CIFAR-100 memory_fixed checkpoints
  (scratchpad output, not kept) found that full-forward calibration cascades (a "25 %" gate removed ~46 % of branch MACs); fixed by sequential calibration.
  **Disclosure:** that check saw A-outcomes for 3 of 30 checkpoints on validation[2500:] (gate above random by +3 to +12 pp, all large absolute drops);
  the fix was chosen because realized rates were wrong, not because of those outcomes. No protocol choice was tuned on them.
