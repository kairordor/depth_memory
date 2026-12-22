# compute_v2 — training the network to be skipped the way it is skipped (pilot)

Written Dec 21 2026 (Claude, jem's request) **before any compute_v2 training**. Read-only on all earlier results; new folders only.

## Why (from compute_v1 and the v3 report, Sec. 8.1 / 9.1–9.2)
1. Untrained per-image skipping costs ~30 pp at 25 %; stochastic depth (SD) cuts this to 1–3 pp → training to skip is the main lever.
2. After SD (random drops), the EMA history gate is **below** random (−5.6 to −6.4 pp at p = .25). Hypothesis H-corr: SD teaches robustness to
   *independent* drops, while gate drops cluster on the same images (low score at one block → low at the next), a pattern never seen in training.
3. Harm is concentrated in the last block of each stage (lesion 10–43 pp vs 1–7 pp mid-stage); a per-block-uniform gate cannot avoid them.
4. Step 3 of the gate argument assumes updates change smoothly along depth; trained ResNets do not (block 14 branch ≈ 1.6–6× its input).

## Design
ResNet-32, CIFAR-100, batch 128, seeds 0 4 42, unchanged core recipe (100 ep, SGD 0.1 cosine, wd 5e-4, best-validation epoch, test once).
Protected blocks = last eligible block of each stage (4, 9, 14), never dropped (structural rule). Other 9 blocks: per-image drop, total rate 0.3625
(≈ 3.26 blocks/image, the same expected number as compute_v1 SD), **no inverted scaling** (train exactly as deployed).

| Variant | Drop rule at the 9 unprotected blocks | Extra loss |
|---|---|---|
| `sdprot` (control) | Bernoulli(0.3625) per image | — |
| `gatesd` | lowest 25 % EMA score in the batch, plus Bernoulli(0.15) of the rest | — |
| `gatesd_smooth` | as `gatesd` | 0.1 · mean ‖F_l − F_{l−1}‖² / ‖x_l‖² over consecutive unprotected blocks |

EMA score as compute_v1: s = ‖x − E‖/‖x‖, E reset to the projected stage-entry input, E ← E/2 + x/2. λ = 0.1 fixed a priori (penalty ≈ 1 % of CE at init); not tuned.

## Evaluation (`skip_eval.py`; calibration val[:2500], evaluation val[2500:]; test set not used for skipping)
Per checkpoint: full; `pgate` (EMA gate on unprotected blocks, p = .25 / .3625 / .5, sequential calibration); `prand` at the gate's realized per-block rates
(3 realizations, same MACs); `plesion_k3` (3 unprotected blocks with smallest calibration lesion drop, all images). Per-image count of skipped blocks.
Also compute_v1 `gate_eval.py` (all-block conditions) on the three new roots. References (read-only): phase-4 ResNet-32, compute_v1 SD ResNet-32, ResNet-20.

## Pre-registered contrasts (paired by seed, 95 % CI; n = 3 resolves ≈ 1 pp)
- **P1 (does gate-in-the-loop fix the mismatch?)** `gatesd`: pgate − prand at p = .3625. Prediction: > 0 (it was −5.6 to −6.4 pp after SD).
- **P2 (is a trained, protected skipper worth it?)** accuracy at ≈ 0.78 MACs of `gatesd` + pgate vs `sdprot` + prand, vs compute_v1 SD + lesion-rank 25 %,
  vs full ResNet-32 and full ResNet-20 (0.59 MACs), all on val[2500:].
- **P3 (smoothness)** `gatesd_smooth` vs `gatesd`: pgate − prand and full accuracy.
- **H-corr check**: SD of skipped blocks per image, pgate vs prand (gate larger ⇒ clustered skips).
Secondary: full-model test accuracy of each variant vs core ResNet-32 (cost of training to skip).

## Run
`bash compute_v2/run.sh all` in screen `depth-skip-v2` (waits for `results_bounded`, then test → train 9 runs → eval → summarize).
Steps alone: `test | train | eval | summarize`. Stop: one Ctrl+C in the screen; rerun the same command to resume.

## Addendum (Dec 21, before compute_v2 training started): closest prior work, read in full or in part
| Work | Skip signal | Router | Trained with skipping | Domain | Protected parts | Random-routing control |
|---|---|---|---|---|---|---|
| Mixture-of-Depths (Raposo 2024, arXiv 2404.02258) | learned linear score r = wᵀx; per-block top-k (capacity 12.5 %), output r·f(x)+x | learned; aux predictor for inference | yes, jointly | LM transformers | only every other block routed | random-score top-k "drastically worse" than learned |
| DLO (2024, arXiv 2407.11030) | label = cosine(attention out, attention+MLP out) **within** a layer; bottom (1−ρ) kept | learned linear router + BCE to those labels; top-k in training, threshold at inference | yes, during SFT | LLaMA SFT | attention never skipped (MLP only) | none; no raw-similarity-only ablation |
| Norm-Agnostic ResNets / NAG (Figliolia & Millidge 2026, arXiv 2606.16112) | learned rotation-angle modulator on the normalized residual direction | learned (+ PID threshold) | yes | MoE transformers | uniform attention skipping hurt | learned router-MoD baseline only |
| ConvNet-AIG / SkipNet / BlockDrop (2017–18) | learned gate on pooled features | learned | yes | CNNs | — | AIG already run here (compute_v1) |
| Skip-Conv / DeltaCNN (2021–22) | change since the **previous frame** | learned gate / threshold | yes / no | video CNNs | — | — |
| ShortGPT, Flash-Unified, CALM | input–output similarity of a layer | none | no | LLMs | — | static-rank / sim-rank already here |

Differences of this study (to be claimed only if supported): (i) the skip score is **across depth** (block input vs an EMA of earlier block inputs), not within a layer
and not across time; (ii) it is **parameter-free** and used directly as the training-time drop rule (DLO uses similarity only as labels for a learned router);
(iii) every gate is judged against **rate-matched random routing at identical per-block MACs** (MoD's random control used a different rate structure);
(iv) the link to the memory models of Part I (the same quantity x − M is what learned memory reads, with β < 0 amplifying it).
Planned literature baselines on the same split (training needs jem's go): MoD-style learned top-k router with the same protected blocks and capacity
(`modprot`), plus the existing compute_v1 AIG, SD, sim-rank, lesion-rank and ResNet-20 results.
