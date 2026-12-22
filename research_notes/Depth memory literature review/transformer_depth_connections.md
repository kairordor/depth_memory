# Cross-depth connections and learned depth history in Transformers / LLMs / ViTs (2020-2026), as related work for the CNN depth-memory study

Scope note: sources were read on 2026-12-17 via arXiv abstract/HTML pages. Numbers marked "(paper's own)" come from the method authors and are not independent replications. Where a venue could not be confirmed from a fetched page, it is marked "venue not verified". Our design for comparison: one extra tensor M per stage, M_l=(1-η)M_{l-1}+ηx, shortcut S=(1-β)x+βM_{l-1}, scalar η,β per block (fixed 0.5 or learned); the memory enters only the shortcut, not the residual-branch input.

## Overview of methods (mechanism, where gains appear, overhead)

### Takeaway
Since 2024 many papers replace the fixed residual sum with a learned mix of earlier layer outputs. Static scalar mixing (DenseFormer, GRN-v1, static Hyper-Connections, LAuReL-RW) gives small but positive gains in the authors' own LM runs. Input-dependent mixing (MUDDFormer, DCA, dynamic HC, Attention Residuals) gives clearly larger gains. The successful designs also do things our memory does not: they widen the residual stream, read history into the branch input (Q/K/V), or reach back to the embedding or first layer.

### Cited Findings

**DenseFormer (Depth-Weighted Averaging, DWA).** Pagliardini, Mohtashami, Fleuret, Jaggi, "DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging," arXiv:2402.02622 (2024; published at NeurIPS 2024 per common citation, venue not verified on the fetched page).
- Mechanism: after each block, a weighted average of all earlier block outputs plus the input embedding. The weights are learned scalars, static (not input-dependent), and initialised to the identity so the model starts as a standard Transformer. They add d(d+3)/2 parameters for depth d. Variants: dilation k (every k-th earlier block) and period p (a DWA every p blocks); recommended 4x5 — [arXiv HTML](https://arxiv.org/html/2402.02622)
- Gains on OpenWebText2 (3 seeds, 40k steps, batch 400×256 tokens): 48 layers, 378M parameters, perplexity 18.61 → 17.84 (1x1) / 17.87 (4x5). 72 layers, 548M: 17.82 → 17.12. The 48-layer DenseFormer roughly matches the 72-layer Transformer, which has ~45% more parameters, and 4x5 is ~1.4× faster at inference. At equal wall-clock (8.04 h vs 8.09 h) it reaches 17.87 against 18.33. PG-19: 24 layers 20.13 → 19.60; 48 layers 18.94 → 18.43 — [arXiv HTML](https://arxiv.org/html/2402.02622)
- Overhead: negligible parameters and memory. 4x5 at 48 blocks takes 657 ms per training iteration with the optimised implementation. Inference throughput for 1x1 at 48 layers is 4.65 vs 5.94 batches/s, i.e. not free — [arXiv HTML](https://arxiv.org/html/2402.02622)
- Ablations: "Skips with Gains" (18.45), "Last K" and "Connect to Last" sparsity are worse than full DWA. No vision or CNN experiments; DenseNet is cited only as motivation — [arXiv HTML](https://arxiv.org/html/2402.02622)

**Hyper-Connections (HC).** Zhu, Huang, Huang, Zeng, Mao, Wu, Min, Zhou (ByteDance Seed), "Hyper-Connections," arXiv:2409.19606, ICLR 2025 — [arXiv HTML](https://arxiv.org/html/2409.19606); [ICLR 2025 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/f1e8ff97057e0c3f6bcb7018c78d4df1-Paper-Conference.pdf)
- Mechanism: the residual stream is copied into n parallel hidden vectors (expansion rate n). Learnable width connections mix the copies, and depth connections weight each layer's output into them. SHC uses static learned scalars. DHC predicts the weights from the input (normalised linear map + tanh), per token. Pre-Norm and Post-Norm are special cases with non-trainable matrices — [arXiv HTML](https://arxiv.org/html/2409.19606)
- OLMo-1B, 500B tokens: baseline V2 loss 2.811, PPL 18.023, downstream 62.5. DHC×4 (tanh): 2.781, 17.509, 63.8. DHC×4 without tanh: downstream 64.4. OLMo-7B DHC×4: V2 loss 2.559 vs 2.581, downstream 71.0 vs 70.1, fewer loss spikes. OLMoE-1B-7B: ARC-C 41.8 → 47.8, and many metrics reach baseline with ~half the tokens — [arXiv HTML](https://arxiv.org/html/2409.19606)
- **Expansion rate n=1 (a single stream with learned scalar weights) is worse than the baseline: V2 loss 2.819 vs 2.811, downstream 62.3 vs 62.5.** Gains grow up to n=4, and n=8 adds little. SHC ≈ DHC at n=2; at n=4 DHC 2.781 vs SHC 2.791. Making the width connections non-trainable hurts more than freezing B — [arXiv HTML](https://arxiv.org/html/2409.19606)
- Vision. ImageNet ViT/16-Base: 76.38 → SHC 77.60 / DHC 77.26. ViT/16-Large: 77.25 → SHC 78.38 / DHC 79.94. DiT-XL/2 FID 2.36 → 2.18 (SHC×2) — [arXiv HTML](https://arxiv.org/html/2409.19606)
- Overhead: OLMo-1B DHC×4 adds ~0.03% parameters and ~0.2% FLOPs, but measured memory rises ~26% (1B) and ~28% (7B) — [arXiv HTML](https://arxiv.org/html/2409.19606)

**mHC (Manifold-Constrained Hyper-Connections).** Xie, Wei, Cao, Zhao, et al. (DeepSeek-AI, 20 authors), arXiv:2512.24880 (Dec 31, 2025; v2 Jan 5, 2026), preprint — [arXiv abs](https://arxiv.org/abs/2512.24880); [arXiv HTML](https://arxiv.org/html/2512.24880)
- Motivation: unconstrained HC loses the identity-mapping property. In 27B training, HC's composite residual mapping reached an "Amax gain magnitude" of ~3000 (ideal 1), with a loss surge around step 12k. mHC keeps it at ~1.6 — [arXiv HTML](https://arxiv.org/html/2512.24880)
- Mechanism: the residual mixing matrix H_res (n=4) is projected onto the doubly stochastic matrices (Birkhoff polytope) with 20 Sinkhorn-Knopp iterations. H_pre and H_post are made non-negative with a sigmoid (H_post ×2). Products of doubly stochastic matrices stay non-expansive — [arXiv HTML](https://arxiv.org/html/2512.24880)
- Scale: DeepSeek-V3-style MoE at 3B (39.3B tokens and 1.05T tokens), 9B (105B) and 27B (262B). At 27B, baseline / HC / mHC: BBH 43.8 / 48.9 / 51.0; DROP 47.0 / 51.6 / 53.9; GSM8K 46.7 / 53.2 / 53.8; MMLU 59.0 / 63.0 / 63.4; MATH 22.0 / 26.4 / 26.0. Final training loss is 0.021 below the baseline. Training-time overhead is 6.7% at n=4 after kernel fusion and recomputation — [arXiv HTML](https://arxiv.org/html/2512.24880)

**MUDDFormer (Multiway Dynamic Dense connections).** Xiao, Meng, Li, Yuan, arXiv:2502.12170 (v2 May 2025; published at ICML 2025 per common citation, venue not verified on the fetched page) — [arXiv HTML](https://arxiv.org/html/2502.12170)
- Mechanism: weights over all earlier layers (and the embedding) are generated per position from the hidden state by a small MLP, plus a learnable static prior. The block input is split into four separate streams (Q, K, V, residual R), each with its own depth aggregate. Initialised to be equivalent to a standard Transformer — [arXiv HTML](https://arxiv.org/html/2502.12170)
- Static vs dynamic ablation (405M, perplexity): Transformer++ 11.68; static dense 11.44; dynamic dense 11.09; multiway static 11.27; multiway dynamic 10.83; full MUDDFormer 10.77. Dropping individual streams gives Q 10.89, K 10.90, V 11.05, R 11.14 — [arXiv HTML](https://arxiv.org/html/2502.12170)
- Scaling: MUDDFormer-834M matches Transformer++ trained with ~1.89× compute (1.8–2.4× across sizes). MUDDPythia-2.8B matches Pythia-6.9B on Pile perplexity (6.29 vs 6.29). Transformer++ shows diminishing returns past 24 layers, while MUDDFormer keeps improving to 42 layers — [arXiv HTML](https://arxiv.org/html/2502.12170)
- Overhead: in theory +0.23% parameters and +0.4% FLOPs. Measured (2.8B): training throughput 84.0% and inference 90.0% of the baseline; activation memory +17–29% — [arXiv HTML](https://arxiv.org/html/2502.12170)
- Vision (ImageNet-1k): ViT-S/16 53.4 → 56.9 at epoch 90 and 76.0 → 78.1 at epoch 300. MUDDViT-S beats the 1.72× larger ViT-M/16 (77.9). The authors note the gain shrinks with more epochs — [arXiv HTML](https://arxiv.org/html/2502.12170)

**DeepCrossAttention (DCA) / Generalized Residual Networks (GRN).** Heddes, Javanmard, Axiotis, Fu, Bateni, Mirrokni (Google Research), arXiv:2502.06785, ICML 2025 (PMLR v267) — [arXiv HTML](https://arxiv.org/html/2502.06785); [PMLR](https://proceedings.mlr.press/v267/heddes25a.html)
- Mechanism ladder: GRN-v1 has one scalar per earlier layer (≈DenseFormer); GRN-v2 has per-dimension weights; GRN-v3 adds an input-dependent term. DCA uses three GRN-v3 instances to build Q, K and V from the stack of earlier outputs — [arXiv HTML](https://arxiv.org/html/2502.06785)
- **Ablation, 6 layers, LM1B perplexity: Transformer 18.98; GRN-v1 (scalar) 18.80; GRN-v2 (per-dimension) 18.43; GRN-v3 (input-dependent) 18.41; DCA 18.06.** In the same setting: LAuReL-PA 18.99, 1x1-DenseFormer 18.80, Hyper-Connections 18.65. C4, 13 layers, ~179M parameters: Transformer 21.534; DenseFormer 21.168; HC(4) 21.077; HC(10) 20.718; LAuReL-PA 20.951; 8-DCA 20.392 — [arXiv HTML](https://arxiv.org/html/2502.06785)
- Reaches the Transformer's final perplexity in ~1/3 of the training time. Per-step throughput drops, though (2-DCA 5.39 vs 8.14 batches/s) — [arXiv HTML](https://arxiv.org/html/2502.06785)

**LAuReL (Learned Augmented Residual Layer).** Menghani, Kumar, Kumar (Google), arXiv:2411.07501, ICML 2025 — [arXiv abs](https://arxiv.org/abs/2411.07501); [arXiv HTML](https://arxiv.org/html/2411.07501)
- Variants: RW learns scalars α, β in x_{i+1}=α f(x_i)+β x_i (2 parameters per layer, bounded by a softmax or sigmoid). LR adds a low-rank term BA x_i. PA adds learned scalar-weighted contributions of the k=3 previous activations — [arXiv HTML](https://arxiv.org/html/2411.07501)
- ResNet-50 on ImageNet (5 trials): baseline 74.95±0.01; +1 layer 75.20±0.12 (+4.37% parameters); **RW alone (scalar) 75.10±0.10 (+0.003% parameters)**; RW+LR 75.20±0.07; RW+LR+PA 75.25±0.09. The fetched text says the training budget was "one epoch" on 16 TPUv5e. This is unusual and should be checked in the PDF before citing — [arXiv HTML](https://arxiv.org/html/2411.07501)
- LLM-1B (~0.5T tokens) and LLM-4B (~0.5T tokens) used RW+LR, not PA. Most tasks improve (e.g. BoolQ 58.07 → 65.66 at 1B); WMT23 68.32 → 68.24 is the only slight drop. No analysis of the learned weight values — [arXiv HTML](https://arxiv.org/html/2411.07501)

**Value Residual Learning (ResFormer / SVFormer).** Zhou, Wu, Jiang, Obeid, Lan, arXiv:2410.17897 (v5 Jun 2025; published at ACL 2025 per common citation, venue not verified on the fetched page) — [arXiv abs](https://arxiv.org/abs/2410.17897); [arXiv HTML](https://arxiv.org/html/2410.17897)
- Mechanism: V_n = λ_{n,1} V_1 + λ_{n,2} (H_{n-1} W^V_n), a skip from the first layer's attention values into every later layer's values. Variants: fixed λ=0.5 (Identity), learnable λ, a softmax-initialised "Plus" variant, and sparse/dense versions — [arXiv HTML](https://arxiv.org/html/2410.17897)
- Gains: the same validation loss with 16.11% fewer parameters and 20.3% less training data. 82M (8 layers): loss 2.739 → Identity 2.712 → Learnable 2.705 → Plus 2.681. Models of 82M–468M on ~20B SlimPajama tokens, plus a 1.6B model on ~200B tokens — [arXiv HTML](https://arxiv.org/html/2410.17897)
- **Hidden-state (residual-stream) skips from H_0 do not work as well: equal-weight initialisation hurts (2.781 vs 2.739); zero initialisation gives 2.722, smaller than the value residual. DenseFormer in the same setup gets 2.722.** Only V_1 skips give significant gains. V_2 adds little, and skips from later layers can hurt — [arXiv HTML](https://arxiv.org/html/2410.17897)

**Attention Residuals (AttnRes) and 2026 follow-ups.**
- Kimi Team (Guangyu Chen, Yu Zhang, Zhilin Yang, et al.), "Attention Residuals," arXiv:2603.15031 (Mar 16, 2026). Softmax attention over earlier layer outputs with "learned, input-dependent weights." Block AttnRes attends over block-level summaries to save memory. Integrated into Kimi Linear (48B total / 3B active) and pre-trained on 1.4T tokens. The authors report less PreNorm dilution, more uniform output magnitudes and gradients across depth, and gains on all evaluated tasks. Exact numbers could not be extracted (the HTML/PDF did not render for me) — [arXiv abs](https://arxiv.org/abs/2603.15031)
- Luo, Cai, Hu, "Delta Attention Residuals," arXiv:2605.18855 (May 2026). Standard AttnRes attends over cumulative, highly redundant states, which causes "routing collapse in deeper layers": the maximum attention weight is ~0.2, nearly uniform. Attending over per-sublayer deltas raises it to ~0.6 and gives 1.7–8.2% lower validation perplexity at 220M–7.6B — [arXiv abs](https://arxiv.org/abs/2605.18855)
- Further 2026 variants (titles and abstracts seen in search only): Low-Rank AttnRes (arXiv:2607.09694), Dual AttnRes (2607.18730), Role-Decoupled AttnRes (2608.01075, separate depth routes for Q/K vs V), Multi-Stream AttnRes (2610.13630), ARLoop (2611.05234; sliding-window depth attention matches full history in looped Transformers) — [search listing: Low-Rank](https://arxiv.org/html/2607.09694v1); [Role-Decoupled](https://arxiv.org/abs/2608.01075); [ARLoop](https://arxiv.org/html/2611.05234v1)

**DAGFormer (2026 matched comparison).** Yang, Hao, Zhai, "DAGFormer: Global Topology Prediction for Transformer Cross-Layer Connections," arXiv:2610.19625 (Oct 2026), preprint. It trains all baselines with one recipe (~21 tokens/parameter, seed 42; only the 300M pair repeated with a second seed) — [arXiv HTML](https://arxiv.org/html/2610.19625v1)
- WikiText-2 NLL (nats) at 75M / 150M / 300M. Vanilla 4.997 / 4.268 / 3.808; DenseFormer 5.027 / 4.246 / 3.745; SHC 5.042 / 4.247 / –; DHC×4 4.964 / 4.220 / 3.692; mHC 4.913 / 4.209 / 3.652; MUDDFormer 4.974 / 4.041 / 3.649; DAGFormer 4.711 / 4.085 / 3.544 — [arXiv HTML](https://arxiv.org/html/2610.19625v1)

**Brief: scalar residual scaling and gating (pre-2022, background only; not re-read this session).** Highway Transformer (Chai et al., arXiv:2004.08178, 2020) adds self-gating to the Transformer residual path. ReZero (Bachlechner et al., arXiv:2003.04887, 2020) multiplies each branch by a scalar initialised at 0. LayerScale (Touvron et al., CaiT, arXiv:2103.17239, 2021) uses per-channel branch scales initialised small. These are per-branch scaling, not mixing over earlier layers — [ReZero](https://arxiv.org/abs/2003.04887); [CaiT](https://arxiv.org/abs/2103.17239); [Highway Transformer](https://arxiv.org/abs/2004.08178)

### Inferences
- Our memory is closest to a static, scalar, single-extra-stream version of HC/DenseFormer (an EMA instead of a free weight per earlier layer). It reads history only into the shortcut, never into the residual-branch input. In the transformer literature this is the weakest corner of the design space.
- Several papers report the most benefit when history feeds the branch input (Q/K/V streams in MUDD and DCA, values in ResFormer) rather than only the residual sum.

### Gaps
- Exact AttnRes numbers (compute multiplier, benchmarks, learned depth-attention maps) could not be extracted.
- Venues of DenseFormer, MUDDFormer and ResFormer were not confirmed from fetched pages.
- LAuReL's "one epoch" ResNet-50 budget needs to be checked in the PDF.

## Key question 1: Do static scalar depth weights (like ours) help, or only dynamic/input-dependent ones?

### Takeaway
Static scalar weights help a little in most of the authors' own LM experiments, but less than per-dimension or input-dependent weights in every head-to-head ablation found. In two places they are at or below baseline: HC with n=1, and DenseFormer/SHC at 75M in a matched 2026 comparison. Two results temper "dynamic is required": DAGFormer's learned dynamic graph collapses to a mostly static per-position graph, and ResFormer's fixed λ=0.5 already helps. These suggest that *where* history is injected (value stream, widened stream) matters as much as input dependence.

### Cited Findings
- DCA ladder (6-layer LM1B perplexity): scalar GRN-v1 −0.18; per-dimension GRN-v2 −0.55; input-dependent GRN-v3 −0.57; full DCA −0.92, all relative to 18.98. Most of the jump comes from going per-dimension, not from going input-dependent — [DCA](https://arxiv.org/html/2502.06785)
- MUDDFormer 405M: static dense −0.24 perplexity vs dynamic dense −0.59; multiway static −0.41 vs multiway dynamic −0.85 — [MUDDFormer](https://arxiv.org/html/2502.12170)
- HC: SHC and DHC similar at n=2; DHC better at n=4 (2.781 vs 2.791). On ViT-B, SHC (77.60) was better than DHC (77.26). n=1 is worse than baseline — [HC](https://arxiv.org/html/2409.19606)
- DenseFormer (static scalars) at 48 layers: −0.77 perplexity, matching a 72-layer model — [DenseFormer](https://arxiv.org/html/2402.02622)
- LAuReL-RW (2 scalars per layer) on ResNet-50 ImageNet: +0.15 pp (75.10±0.10 vs 74.95±0.01), i.e. within ~1.5 SD of the RW run — [LAuReL](https://arxiv.org/html/2411.07501)
- Matched 2026 comparison: DenseFormer (5.027 vs 4.997) and SHC (5.042) are worse than vanilla at 75M and only slightly better at 150M. In DAGFormer's own model, replacing the per-token predictor by its per-position mean costs ≤0.005 nats, i.e. the "dynamic" graph is mostly static. A version trained with no token input recovers only 17–23% of the gain. Learning dynamically appears to matter for finding the graph, even if the final graph is static — [DAGFormer](https://arxiv.org/html/2610.19625v1)
- Fixed λ=0.5 value residual (no learning) improves loss 2.739 → 2.712; learnable gives 2.705 — [ResFormer](https://arxiv.org/html/2410.17897)

### Inferences
- Our null result (±0.5 pp at ~0.1–1.0 pp seed SD) fits what the literature implies for a static scalar, single-stream, shortcut-only design. The closest transformer analogues (HC n=1; DenseFormer/SHC at 75M; LAuReL-RW +0.15 pp) give small, zero or negative effects. The draft's planned next steps (per-channel, input-dependent) are the directions the literature supports. DCA indicates per-dimension may already capture most of the gain.
- HC's n=1 failure is a direct parallel: without widening the stream, learned depth/width scalars did not help.

### Gaps
- No paper found tests static scalar depth mixing with multi-seed equivalence testing. Most report single runs (DAGFormer explicitly single-seed except one pair). Small LM gains (e.g. −0.18 perplexity) therefore have unknown seed variance.

## Key question 2: Do gains depend on scale or training length? Any results for vision/CNNs at CIFAR scale?

### Takeaway
Reported gains tend to shrink with width, model size and training epochs, but persist or grow with depth. Gains are reported mostly for deep (24–72-layer) LMs with billions of tokens. For vision, results exist only for ViTs and DiT on ImageNet and for ResNet-50 (LAuReL). No CIFAR-scale CNN results were found for any of these methods.

### Cited Findings
- DCA: the gain shrinks with width on LM1B (−2.82 perplexity at width 64 → −0.39 at width 1024) and with model size on C4 (−1.443 → −0.402). It is maintained with depth (30-layer DCA beats a 42-layer Transformer) — [DCA](https://arxiv.org/html/2502.06785)
- MUDDViT-S: +3.5 pp at epoch 90 shrinks to +2.1 pp at epoch 300; the authors attribute this to repeated passes over the same data — [MUDDFormer](https://arxiv.org/html/2502.12170)
- MUDDFormer: Transformer++ saturates past 24 layers while MUDD keeps improving to 42 layers. Gains are reported up to 2.8B parameters — [MUDDFormer](https://arxiv.org/html/2502.12170)
- DenseFormer: the gain at 48 and 72 layers is similar (−0.77, −0.70 perplexity) — [DenseFormer](https://arxiv.org/html/2402.02622)
- DenseFormer/SHC turn from worse to better than vanilla between 75M and 150M in the matched DAGFormer study — [DAGFormer](https://arxiv.org/html/2610.19625v1)
- HC gains hold at 7B and in MoE, but unconstrained HC became unstable at 27B (gain ~3000, loss surge). mHC was needed to scale — [HC](https://arxiv.org/html/2409.19606); [mHC](https://arxiv.org/html/2512.24880)
- AttnRes "routing collapse in deeper layers": depth-attention becomes nearly uniform (max weight ~0.2) over cumulative states — [Delta AttnRes](https://arxiv.org/abs/2605.18855)
- Vision results found: HC ViT-B/L ImageNet (+1.2 / +2.7 pp, best of SHC/DHC); MUDDViT-S (+2.1 pp at 300 epochs); LAuReL ResNet-50 (+0.15 to +0.30 pp); DiT FID 2.36 → 2.18 — [HC](https://arxiv.org/html/2409.19606); [MUDDFormer](https://arxiv.org/html/2502.12170); [LAuReL](https://arxiv.org/html/2411.07501)
- ResFormer gains depend on sequence length and cumulative learning rate — [ResFormer abs](https://arxiv.org/abs/2410.17897)

### Inferences
- Our setting (CIFAR, ResNet-32 with 5 blocks per stage, i.e. only ~4 eligible blocks per memory, 100 epochs) is outside where these effects are reported. Stages are short, memory resets every stage, and long training on small data is the regime where MUDD's gain shrinks. This is a plausible reason for a null, not a proof.
- The DCA width trend (larger gains for narrow models) would predict *larger* gains for narrow CIFAR ResNets (16–64 channels). Our null does not fit that prediction. One difference is that DCA's per-dimension/input-dependent weights, not scalar ones, drive most of its gain.
- "Gains grow with depth" in LMs is not mirrored in our ResNet-62/110 results (+0.56 then −0.44 pp). But our memory resets at each of 3 stages and the LMs have no stages, so depth is not comparable one-to-one.

### Gaps
- No CIFAR-10/100 or CNN-at-CIFAR-scale results were found for DenseFormer, HC, mHC, MUDD, DCA, ResFormer or AttnRes. An "attention-over-layers for CNN" search was not done in this session, so CNN-specific work (e.g. layer-attention ResNets, RLA follow-ups) should be covered by the CNN-side review.
- No independent reproduction reported a full disappearance of these gains under tuned baselines. Only the matched, mostly single-seed DAGFormer comparison and the DCA side-tables show static methods near baseline.

## Key question 3: Do learned-weight analyses agree with our pattern (negative weights, skip-from-earlier-layer)?

### Takeaway
Yes, qualitatively. Transformer analyses report seed-consistent patterns, signed and negative weights on early sources in later layers, and strong long-range skips to the embedding or first layer. Ablating learned connections in those models also destroys performance, i.e. reliance like ours. The difference is that in those papers reliance came together with an accuracy gain.

### Cited Findings
- DenseFormer: weights averaged over 3 seeds are described as consistent across seeds and appear within ~5k iterations. They show high weight on the current and immediately preceding blocks, and an **embedding weight that is positive in early layers and negative in later layers**. An aggregation block near the end weights all previous layers. **Dropping >15% of the smallest weights after training sharply increases perplexity** — [DenseFormer](https://arxiv.org/html/2402.02622)
- HC: a Λ-shaped pattern, where layers mostly use a few adjacent layers and bottom layers are reused widely. The embedding feeds most layers but is dropped before the final layer. **Long-range connections often come in pairs of opposite sign across hyper-hidden vectors**, which the authors read as cancelling in the final sum. Some layers (e.g. 11 and 12) behave like **parallel blocks**. With n=1 the Λ pattern does not appear and layer 17 has no outgoing connections — [HC](https://arxiv.org/html/2409.19606)
- MUDDFormer: the value stream puts a large, dynamic weight on the **first layer's output** in most layers (a long-range channel). Patterns differ across the Q/K/V/R streams. Adjacent-layer cosine similarity in Pythia is >0.97 vs lower in MUDDPythia, and attention-head activity is ~2.4× higher — [MUDDFormer](https://arxiv.org/html/2502.12170)
- ResFormer: later layers rely more on V_1; learnable λ finds sparse patterns similar to the best hand-tuned sparse variant (layers 6–8 of 8) — [ResFormer](https://arxiv.org/html/2410.17897)
- DCA/GRN: most weight goes to the inputs and the last few layers — [DCA](https://arxiv.org/html/2502.06785)
- DAGFormer: most mixing mass goes to **skip sources rather than the previous layer** (previous layer 17–61% of query mass, 2–24% of value mass). Each head uses 2–5 sources. Removing every skip raises loss to 9–10 nats, and zeroing the smallest quarter costs 0.27 nats. Coefficients are signed by design, but negative values are not analysed — [DAGFormer](https://arxiv.org/html/2610.19625v1)
- mHC deliberately forbids negative and expansive mixing (doubly stochastic, non-negative). Unconstrained HC's mixing products grew to gain ~3000, which caused instability at 27B — [mHC](https://arxiv.org/html/2512.24880)
- Residual-stream interpretability: in Llama 3.1 and Qwen 3, second-half layers contribute much less to the residual stream than first-half layers. Deeper models spread the same computation over more layers rather than composing new sub-results. Csordás, Manning, Potts, "Do Language Models Use Their Depth Efficiently?", arXiv:2505.13898, NeurIPS 2025 — [arXiv HTML](https://arxiv.org/html/2505.13898v2); [NeurIPS poster](https://neurips.cc/virtual/2025/poster/118586)

### Inferences
- Our negative β (S ≈ 2x − M, subtracting history) matches DenseFormer's negative late embedding weights and HC's opposite-sign long-range pairs. Learned depth mixers commonly use negative weights to *remove* earlier content from later representations. This is a known, reproducible behaviour, not a quirk of our model.
- Our learned η→1, β→1 at blocks 13–14 (block 14's shortcut = input of block 13) resembles HC's "parallel block" pattern and DAGFormer's finding that mass goes to skip sources rather than the previous layer. In our case it reroutes block 13's residual output out of the identity path.
- mHC's motivation (unconstrained mixing → exploding composite gain) parallels our observation that fixing β=−1 in consecutive blocks without a ramp made activations grow and training fail. A non-negative/convex constraint (β∈[0,1], as in EMA) is the remedy the literature converged on at scale. Our learned β uses tanh and can go negative.
- On reliance vs benefit: DenseFormer pruning and DAGFormer skip removal show the same collapse under test-time ablation that we report (−21.6 to −77.1 pp). Those papers present the collapse alongside gains, never as evidence of benefit, so our "reliance ≠ benefit" point is a useful methodological addition; no paper found makes it explicitly.

### Gaps
- No paper found trains a fixed copy of the learned pattern from scratch (our "pattern as fixed design" test). DAGFormer's "no token input from scratch recovers 17–23%" is the closest analogue and suggests the learning dynamics matter. This contrasts with our fixed pattern, which matched learned memory.
- AttnRes learned depth-attention maps were not accessible.
