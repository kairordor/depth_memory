# compute_v3 — does depth history add information to a learned router? (experiment E)

Written Dec 22 2026 (Claude, jem's request: "move on to the next experiment") **before any compute_v3 code was run on data or any training**.
New folder; compute_v2 code and results are imported/read only, never written. Report v4 (paper_full_v4) Sec. 10.2 is the starting point.

## Why
compute_v2 showed: the parameter-free EMA history gate, even trained in the loop, only reaches the level of rate-matched random drops,
while a Mixture-of-Depths-style learned router (MoD-prot, router on GAP(x)) beats random by +1.5 to +3.2 pp. Two readings remain open:
(R1) depth history carries no information about which images need a block; (R2) it carries information that the fixed score s = ||x-E||/||x||
does not use (e.g. the *direction* of the change, cf. v4 finding that update norm predicts harm poorly). The cleanest test: give the learned
router the history and see whether it gets better. If not, the negative result reads "history carries nothing a learned router can use".

## Design (identical to compute_v2 MoD-prot except the router input)
ResNet-32, CIFAR-100, batch 128, seeds 0 4 42, unchanged core recipe (100 ep, SGD .1 cosine, wd 5e-4, best-validation epoch, test once).
Protected blocks 4, 9, 14; at the 9 others: drop the lowest-25 % router logits of the batch + Bernoulli(.15) of the rest (total .3625), no inverted
scaling, kept branch x 2*sigmoid(logit), router Linear zero-initialised. E = shadow EMA of block inputs (eta .5) reset to the projected stage-entry
input, taken *before* the update at block l (exactly as compute_v1/v2).

| Variant | Router input (per image) | Params / router |
|---|---|---|
| `modprot` (reference, existing compute_v2 runs, read-only) | GAP(x_l) | C+1 |
| `modhist_s` | [GAP(x_l), s_l],  s_l = ‖x_l − E_{l−1}‖/‖x_l‖ | C+2 |
| `modhist_v` | [GAP(x_l), GAP(x_l − E_{l−1})] (= linear in GAP(x), GAP(E): the router sees the pooled history) | 2C+1 |

Features are not detached (as GAP(x) in modprot). Shared backbone tensors are initialised identically to the same-seed modprot run; data order identical.

## Evaluation
compute_v2 `skip_eval` protocol unchanged (calibration val[:2500], evaluation val[2500:], test set not used for skipping): full; pgate (router logit) at
p = .25 / .3625 / .5 with sequential calibration; prand at the gate's realized per-block rates (3 realizations); plesion_k3; per-image skip counts.
Also full-depth test accuracy / NLL at the best-validation epoch.

## Pre-registered contrasts (paired by seed, 95 % CI, t(.975,2) = 4.30; n = 3 resolves ≈ 1 pp)
- **E1 (primary)**: modhist_v pgate − modprot pgate at p = .3625. History (direction) adds information if > 0 with CI excluding 0.
- **E2**: modhist_s pgate − modprot pgate at p = .3625 (does the scalar history score add anything?).
- **E3**: pgate − prand for each new variant (does the router stay informative?), and modhist_x − modprot on that contrast.
- Secondary: full test accuracy vs modprot; learned weight on the history features (share of logit variance from the history part, calibration images).
Reading: E1/E2 CI including 0 = "no evidence that history adds to a learned router" (not equivalence: n = 3).
Caveat stated in advance: modhist_v has C more router parameters than modprot; a gain could be capacity, not history (router has 65–129 params
against ~470 k in the network, so this is unlikely to matter, but it is not controlled).

## Run
`bash compute_v3/run.sh all` in screen `depth-router-hist` (test -> train 6 runs -> eval -> summarize). Steps alone: `test | train | eval | summarize`.
Stop: one Ctrl+C in the screen; rerun the same command to resume. ≈ 6 × 52 min + ≈ 15 min eval.
