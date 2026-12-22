# CNN architectures that reuse or aggregate features from earlier layers (cross-depth feature reuse / layer aggregation)

Scope: related work for the within-image depth-memory study (CIFAR ResNet-32/62/110, EMA memory M_l=(1-η)M_{l-1}+ηx, shortcut S=(1-β)x+βM_{l-1}, scalar η, β per block; null result within ±0.5 pp over 5 seeds).
Compiled 2026-12-17. Numbers marked "verified" were read from the paper's text or tables in this session. Items with only mechanism-level citations (no numbers) are marked as such.

## Q1. Which methods report gains on CIFAR with ResNet-sized models, and how large are they compared with seed noise (~0.2-0.5 pp)?

### Takeaway
Gains of about 0.5-3 pp on CIFAR are reported for **input-dependent, channel-wise, learned** depth aggregators: RLA, MRLA, DIANet, Dynamic Layer Attention (DLA-2024), and dense weighted-normalized shortcuts (DSNet). Almost all of them come from **single runs** with no error bars. The only table found with 5-run mean±std (Wang et al., IJCAI 2024) shows CIFAR-100 gains of 2-3 pp over ResNet. In that same table, plain SE channel attention, which uses no history across depth, gets most of the gain at ResNet-110. On CIFAR-10 the RLA gain for ResNet-110 is 0.47 pp, from a single best-validation run, which is the size of seed noise.

### Cited Findings

**Recurrent Layer Aggregation (RLA)**: Jingyu Zhao, Yanwen Fang, Guodong Li, "Recurrence along Depth: Deep Convolutional Neural Networks with Recurrent Layer Aggregation," NeurIPS 2021, arXiv:2110.11852.
- Mechanism: a separate hidden state h with k channels runs along depth. Update: h^t = g2[g1(y^t) + h^{t-1}], with y^t = f1^t[Concat(h^{t-1}, x^{t-1})]. The shared 1×1 conv and the recurrent 3×3 conv unit are **shared within a stage**, BN is unshared, h^0 = 0, and h is average-pooled between stages. The last h is concatenated with the CNN output before the classifier. k = 4 (ResNet-110 CIFAR), k = 12 (ResNet-164 / Xception CIFAR), k = 32 (ImageNet ResNet-50). So RLA adds **extra channels, a learned transition and an input-dependent state**. — [arXiv HTML](https://arxiv.org/html/2110.11852v1)
- CIFAR test error, Table 2 (original paper / re-implementation / RLA): C-10 ResNet-110 6.37 / 6.35 / **5.88** (+0.07M params, +0.37M FLOPs); C-10 ResNet-164 5.46 / 5.72 / 4.95; C-100 ResNet-110 26.88 / **28.51** / 27.44; C-100 ResNet-164 24.33 / 25.22 / 23.78. — [arXiv HTML](https://arxiv.org/html/2110.11852v1)
- Table 2 has no std and no run count. The paper reports "the model with the highest validation accuracy." Training: 300 epochs, SGD with Nesterov, lr 0.1, decayed at epochs 150 and 225, batch 128, wd 1e-4, 45k/5k split. — [arXiv HTML](https://arxiv.org/html/2110.11852v1)
- Note: on CIFAR-100 ResNet-110 the re-implemented baseline (28.51) is 1.6 pp worse than the originally reported ResNet-110 (26.88), and RLA (27.44) is **worse than the original baseline**. The reported "gain" depends on the weak re-implementation. — [arXiv HTML](https://arxiv.org/html/2110.11852v1) (our reading of their Table 2)
- ImageNet top-1 error, single run, 120 epochs: ResNet-50 24.70 → +RLA 22.83 (24.37M → 24.67M params, 3.83G → 4.17G FLOPs). Other ResNet-50 variants: +SE 23.29, +ECA 22.52, +ECA+RLA 22.15. ResNet-101 23.60 → +RLA 21.48 (+ECA alone 21.35). — [arXiv HTML](https://arxiv.org/html/2110.11852v1)
- Capacity control, ResNet-50 ImageNet ablation (Table 6): "+32 channels" (25.55M params, 4.24G FLOPs) gives 23.54 top-1 error, against 22.83 for RLA (24.67M, 4.17G). Removing the RLA→main-CNN exchange gives 23.42. Single runs. — [arXiv HTML](https://arxiv.org/html/2110.11852v1)

**Multi-head Recurrent Layer Attention (MRLA)**: Yanwen Fang, Yuxi Cai, Jintai Chen, Jingyu Zhao, Guangjian Tian, Guodong Li, "Cross-Layer Retrospective Retrieving via Layer Attention," ICLR 2023, arXiv:2302.03985.
- Mechanism: attention across layers. The query and key come from GAP of the current layer through 1D convs and a sigmoid, so they are input-dependent. The value comes from a 3×3 depthwise conv, split into H heads by channel. The previous MRLA output is carried forward through a **learned per-channel vector λ_o** (size C). — [arXiv HTML](https://arxiv.org/html/2302.03985v5)
- ImageNet top-1 (Table 1, single runs): ResNet-50 76.1; +SE 76.7; +ECA 77.5; +RLAg 77.2; +MRLA-light 77.7 (25.7M params, 4.2B FLOPs). ResNet-101: 77.4 → MRLA-light 78.7, the same as +ECA (78.7). — [arXiv HTML](https://arxiv.org/html/2302.03985v5)
- Ablation (ResNet-50 ImageNet): without the λ_o·O^{t-1} history term 77.0; λ_o fixed to 1 gives 77.1; adding only the DWConv to the baseline gives 76.6. All single runs. — [arXiv HTML](https://arxiv.org/html/2302.03985v5)
- No CIFAR results in the MRLA paper itself. No seeds or error bars. — [arXiv HTML](https://arxiv.org/html/2302.03985v5)

**Dynamic Layer Attention (DLA-2024; not the same as Deep Layer Aggregation)**: Kaishen Wang et al., "Strengthening Layer Interaction via Dynamic Layer Attention," IJCAI 2024, arXiv:2406.13392.
- Mechanism: per-layer GAP vectors are fed into an RNN (the "Dynamic Sharing Unit", an LSTM-like unit without an output gate). Its context then rescales earlier layers' features, which feed the layer attention. About 5C²/r params per DSU. — [arXiv HTML](https://arxiv.org/html/2406.13392v1)
- CIFAR accuracy, **mean ± std over 5 runs** (Table 1). This is the only multi-seed comparison of this family found:
  - ResNet-110: C-10 93.04±0.33 / C-100 73.00±0.36
  - SE: 94.09±0.11 / 75.01±0.20
  - ECA: 93.76±0.31 / 73.97±0.36
  - DIANet: 94.48±0.08 / 75.31±0.16
  - MRLA-L: 94.49±0.31 / 75.16±0.24
  - DLA-L: 94.66±0.23 / 76.41±0.36 (1.39M vs 1.15M params)
  - ResNet-56: ResNet 92.95 / 72.32; SE 93.60 / 73.51; DIANet 93.88 / 73.87; MRLA-L 94.28 / 74.18; DLA-L 94.55 / 75.46
  - ResNet-20: C-100 ResNet 67.30±0.28; MRLA-L 71.46±0.27; DLA-L 72.26±0.29
  — [arXiv HTML](https://arxiv.org/html/2406.13392v1)
- The epoch count for CIFAR is not stated (it says the training "follow[s] the original ResNet recommendations"). ImageNet baselines were copied from the original papers. — [arXiv HTML](https://arxiv.org/html/2406.13392v1)
- Follow-ups in the same line: Efficient Layer Attention (arXiv:2503.06473), which reports redundant retrievals in layer attention, and Key-Correlated Layer Attention (arXiv:2606.28405). Neither was read in this session. — [search result](https://arxiv.org/pdf/2503.06473); [search result](https://arxiv.org/pdf/2606.28405)

**DIANet (Dense-and-Implicit Attention)**: Zhongzhan Huang, Senwei Liang, Mingfu Liang, Haizhao Yang, "DIANet: Dense-and-Implicit Attention Network," AAAI 2020, arXiv:1905.10671.
- Mechanism: one attention module, a modified LSTM ("DIA-LSTM"), is **shared across all layers** and integrates layer-wise information. Its numbers were not read from the paper itself. — [arXiv abs](https://arxiv.org/abs/1905.10671)
- Third-party 5-run re-implementation: see the DLA-2024 table above (ResNet-110 C-100 75.31±0.16 vs ResNet 73.00±0.36, at 1.37M vs 1.15M params). — [arXiv HTML](https://arxiv.org/html/2406.13392v1)

**Dense weighted-normalized shortcuts (DSNet)**: Chaoning Zhang, Philipp Benz, Dawit Mureja Argaw, Seokju Lee, Junsik Kim, Francois Rameau, Jean-Charles Bazin, In So Kweon, "ResNet or DenseNet? Introducing Dense Shortcuts to ResNet," arXiv:2010.12496 (WACV 2021 per the authors' later citations; venue not verified here).
- Mechanism: each block receives a sum over **all earlier block outputs**. Each term is normalized (GN, no affine) and multiplied by a **learned channel-wise weight**. — [arXiv PDF](https://arxiv.org/pdf/2010.12496)
- CIFAR-100 error, ResNet-50 at 0.25× width (Table 1). "Validation" here is the 10k test set; single runs; 64k iterations.
  - ResNet50: 26.13
  - ResNet50-dense (plain unweighted dense identity sum): **26.33**
  - DSNet, GN + **no weight**: 25.85
  - DSNet, no normalization + weight: 26.26
  - DSNet, BN + weight: 24.90
  - DSNet, GN + channel-wise weight: **24.12**
  - DS2Net: 23.72
  — [arXiv PDF](https://arxiv.org/pdf/2010.12496)
- The authors write that ResNet50-dense "does not achieve better performance than original ResNet50. This demonstrates the failure of naive dense identity shortcut." They also say that "adopting channel-wise weight is crucial for the performance gain." — [arXiv PDF](https://arxiv.org/pdf/2010.12496)
- Full width: CIFAR-100 ResNet50 21.43 → DSNet50 19.95; CIFAR-10 4.82 → 4.54. ImageNet ResNet50 24.01 → DSNet50 22.49 top-1 error, at the same 25.6M params. — [arXiv PDF](https://arxiv.org/pdf/2010.12496)

**DenseNet / Highway / FractalNet / ResNet reference numbers (CIFAR-100+ error, as tabulated in DSNet Table 6)**
- Highway 32.39; FractalNet (38.6M) 23.30; ResNet (1.7M) 27.22; ResNet with stochastic depth (1.7M) 24.58; pre-activation ResNet (10.2M) 22.71; DenseNet k=24 (27.2M) 19.25; DenseNet-BC k=40 (25.6M) 17.18; WRN-28-10 (36.5M) 19.25. Single numbers. The DenseNet and WRN gains come with roughly 15-30× more parameters than ResNet-110. — [arXiv PDF](https://arxiv.org/pdf/2010.12496)
- DenseNet: Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger, "Densely Connected Convolutional Networks," CVPR 2017, arXiv:1608.06993. Concatenates all earlier feature maps, so channels grow by k per layer. Numbers are not re-verified here beyond the DSNet table. — [arXiv abs](https://arxiv.org/abs/1608.06993)
- FractalNet: Gustav Larsson, Michael Maire, Gregory Shakhnarovich, "FractalNet: Ultra-Deep Neural Networks without Residuals," ICLR 2017, arXiv:1605.07648. It has no pass-through or residual connections and "match[es] standard residual networks" on CIFAR and ImageNet. The authors argue that "residual representations may not be fundamental." — [arXiv abs](https://arxiv.org/abs/1605.07648)
- Deep Layer Aggregation: Fisher Yu, Dequan Wang, Evan Shelhamer, Trevor Darrell, "Deep Layer Aggregation," CVPR 2018, arXiv:1707.06484. It "iteratively and hierarchically merge[s] the feature hierarchy" with aggregation nodes (IDA/HDA) instead of one-step skips. It claims better accuracy with fewer parameters. Numbers were not extracted. — [arXiv abs](https://arxiv.org/abs/1707.06484)

**SparseNet**: Ligeng Zhu, Ruizhi Deng, Michael Maire, Zhiwei Deng, Greg Mori, Ping Tan, "Sparsely Aggregated Convolutional Networks," ECCV 2018, arXiv:1801.05895. It aggregates only O(log L) earlier outputs, with exponentially spaced offsets.
- SparseNet (k=24, 100 layers, 2.5M params) reports 4.44 / 22.73 error on C10+ / C100+, against DenseNet-BC (7.9M) at 4.02 / 19.55. Applying the pattern to ResNet "preserves or improves" ResNet's performance. The DenseNet-BC comparison and the "preserves or improves" claim come from search snippets of the paper and were not read in full. — [arXiv](https://arxiv.org/abs/1801.05895)
- A different paper uses the same name: Liu & Zeng, "SparseNet: A Sparse DenseNet for Image Classification," arXiv:1804.05340. — [arXiv](https://arxiv.org/abs/1804.05340v1)

**Momentum ResNets**: Michael E. Sander, Pierre Ablin, Mathieu Blondel, Gabriel Peyré, "Momentum Residual Neural Networks," ICML 2021, arXiv:2102.07870.
- Carries a velocity state across depth (v ← γv + (1−γ)f(x); x ← x + v). Reports **similar** accuracy to ResNets on CIFAR-10/100 and ImageNet, with less memory, not higher accuracy. One snippet gives Momentum ResNet 95.1±0.13 (C-10) and 76.39±0.18 (C-100) over 10 runs. The matching ResNet row was not verified. — [PMLR](https://proceedings.mlr.press/v139/sander21a.html); [arXiv](https://arxiv.org/abs/2102.07870)

**Other methods (mechanism only, numbers not verified in this session)**
- Highway networks: Srivastava, Greff, Schmidhuber, "Training Very Deep Networks," NeurIPS 2015, arXiv:1505.00387. Uses an input-dependent transform/carry gate. — [arXiv](https://arxiv.org/abs/1505.00387)
- Dual Path Networks: Chen et al., NeurIPS 2017, arXiv:1707.01629. Has a residual path plus a densely concatenated path. — [arXiv](https://arxiv.org/abs/1707.01629)
- Resnet in Resnet: Targ, Almeida, Lyman, arXiv:1603.08029 (ICLR 2016 workshop). Has a residual stream and a transient stream. It argues that learning identity weights is hard in ResNets and reports CIFAR-10/100 gains. — [arXiv PDF](https://arxiv.org/pdf/1603.08029)
- CondenseNet: Huang, Liu, van der Maaten, Weinberger, CVPR 2018, arXiv:1711.09224. A DenseNet with learned group convolutions, aimed at efficiency. — [arXiv](https://arxiv.org/abs/1711.09224)
- Weighted residual networks: Shen & Zeng, arXiv:1605.08831. Residual weights start at zero with a small learning rate, reaching 95.3% on CIFAR-10 at 1192 layers. — [arXiv PDF](https://arxiv.org/pdf/1605.08831.pdf)
- Residual Gates: Savarese & Figueiredo. A scalar gate per shortcut gives competitive CIFAR results and better robustness to layer removal. — [PDF](https://home.ttic.edu/~savarese/savarese_files/Residual_Gates.pdf)
- AdaResNet: arXiv:2408.09958. A learned per-layer weight on the skip input. — [arXiv PDF](https://arxiv.org/pdf/2408.09958)
- Active weighted mapping: arXiv:1811.06878. Input-dependent path weights. — [arXiv PDF](https://www.arxiv.org/pdf/1811.06878)

### Inferences
- At ResNet-110 scale on CIFAR-100, the multi-seed evidence (DLA-2024 Table 1) shows a 2-3 pp gain for recurrent or attention-based layer aggregation. That is well outside seed noise. On CIFAR-10 the gains (~1.4-1.6 pp) are smaller but also outside noise. SE alone (+2.0 pp C-100, +1.05 pp C-10 at ResNet-110) gets much of the same gain, and it uses no history across depth.
- The RLA CIFAR numbers are single best-validation runs compared with a re-implemented baseline that is up to 1.6 pp below the published one. Its CIFAR-10 ResNet-110 gain (0.47 pp) is inside the 0.2-0.5 pp seed band reported for our setup.
- These comparisons do not match baselines for training recipe or capacity: RLA/MRLA/DIANet add channels, convs or LSTMs, and the 2024 paper does not state its CIFAR epochs.

### Gaps
- No independent reproduction or failed reproduction of RLA, MRLA or DIANet was found. The OpenReview pages for RLA and MRLA were not read, so reviewer comments on weak baselines are not covered.
- Original numbers for DenseNet, DPN, CondenseNet, RiR, Highway, DLA-2018 and FractalNet were not extracted, except as tabulated in DSNet.
- The DIANet paper's own CIFAR tables were not read. Only the third-party 5-run numbers are given.
- The CIFAR training budget for the DLA-2024 runs is not stated.

## Q2. Which design ingredient seems to carry the gain (extra channels, input-dependent gating, per-channel weights, attention over depth)?

### Takeaway
Where ablations exist, the gain disappears when the aggregation is **unweighted or uses scalar/constant weights**, and appears when it is **channel-wise and/or input-dependent** with normalization. The paper-internal evidence also suggests that part of the gain comes from channel attention or extra convs, not from history itself. In the 5-run CIFAR table, SE (no depth history) closes most of the gap at ResNet-110. MRLA's own ablation credits the depthwise conv and λ_o with about half of its gain.

### Cited Findings
- DSNet ablation (CIFAR-100, ResNet-50 at 0.25×, error): naive unweighted dense identity sum 26.33 vs ResNet 26.13 (no gain). Normalization without weights: 25.85. Weights without normalization: 26.26. GN + channel-wise weights: 24.12. "Adopting channel-wise weight is crucial for the performance gain." — [arXiv PDF](https://arxiv.org/pdf/2010.12496)
- MRLA ablation (ImageNet ResNet-50 top-1): full 77.7. Removing the cross-layer history term gives 77.0. Setting the per-channel λ_o to a constant 1 gives 77.1. Adding only DWConv to the baseline gives 76.6, against 76.1. The authors conclude the gain is "not fully caused by increasing model complexity." Single runs. — [arXiv HTML](https://arxiv.org/html/2302.03985v5)
- RLA ablation (ImageNet ResNet-50 top-1 error): widening by +32 channels gives 23.54 vs 22.83 for RLA. Cutting the RLA→main exchange gives 23.42. The baseline is 24.70. So a large part of the gain (24.70 → 23.54) is reached by width alone, and the exchange path, not a passive side state, carries the rest. Single runs. — [arXiv HTML](https://arxiv.org/html/2110.11852v1)
- In RLA's ImageNet table, ECA alone (22.52, no extra params) beats RLA alone (22.83) on ResNet-50, and ECA+RLA (22.15) adds 0.37 pp. On ResNet-101, ECA 21.35 vs RLA 21.48. In MRLA's table, ResNet-101 + ECA = + MRLA-light = 78.7. — [RLA](https://arxiv.org/html/2110.11852v1); [MRLA](https://arxiv.org/html/2302.03985v5)
- In the 5-run CIFAR table, ResNet-110 C-100: SE 75.01±0.20, MRLA-L 75.16±0.24, DIANet 75.31±0.16, all vs ResNet 73.00±0.36. Only DLA-L (76.41) is clearly above SE. — [arXiv HTML](https://arxiv.org/html/2406.13392v1)
- Momentum ResNets carry a velocity state with a scalar γ and report similar, not better, accuracy. Their stated benefit is memory. — [PMLR](https://proceedings.mlr.press/v139/sander21a.html)
- FractalNet reaches ResNet-level accuracy without any residual or pass-through. The authors suggest that the ability to move from shallow to deep during training, not the residual or reuse structure, matters. — [arXiv abs](https://arxiv.org/abs/1605.07648)

### Inferences
- The common ingredient of the methods that reportedly help is a **learned, channel-wise (often input-dependent) recalibration of features** combined with aggregation, plus small added capacity (convs or LSTMs). The two ablations closest to our design (DSNet's unweighted dense sum, and MRLA with λ_o = 1) give no gain or lose most of it.
- Our memory (scalar η, β, no input dependence, no extra channels) is the "stripped" variant that these ablations suggest should not help. This is consistent with our null result.

### Gaps
- No paper found isolates "scalar learned weight on an earlier-block state" against "per-channel weight" against "input-dependent weight" in one multi-seed CIFAR ResNet experiment. DSNet's "no weight" vs "channel-wise weight" (single run) is the closest. DSNet has no scalar-weight row.

## Q3. Is there evidence that agrees with our null result (simple scalar mixing of earlier states gives no gain)?

### Takeaway
Yes, though indirectly. Several papers report that naive or scalar mixing of earlier states with the identity path gives no gain or hurts: He et al. 2016 (scaling the shortcut or the residual), DSNet (unweighted dense identity sum), MRLA (λ_o constant), and Momentum ResNet (equal accuracy). No dedicated, multi-seed null-result paper on scalar depth-history mixing in CIFAR ResNets was found. Our study would fill that gap.

### Cited Findings
- He, Zhang, Ren, Sun, "Identity Mappings in Deep Residual Networks," ECCV 2016, arXiv:1603.05027. Table 1, ResNet-110 CIFAR-10 test error (median of 5 runs; "fail" = error > 20%):
  - original: 6.61
  - constant scaling 0.5 on the shortcut (residual ×1): fail
  - constant scaling 0.5 on both the shortcut and F ("frozen gating"): 12.35
  - exclusive gating: 8.70 (b_g = −6)
  - shortcut-only gating: 6.91 (b_g = −6) / 12.86 (b_g = 0)
  - 1×1 conv shortcut: 12.22
  - dropout shortcut: fail
  
  Reason given: with h(x) = λx and λ < 1 at every block, the backward shortcut signal is multiplied by ∏λ_i, which "can be exponentially small and vanish." — [ar5iv](https://ar5iv.labs.arxiv.org/html/1603.05027)
- DSNet: a plain dense identity sum of all earlier outputs gives 26.33 vs 26.13 for ResNet on CIFAR-100 (single run), "the failure of naive dense identity shortcut." — [arXiv PDF](https://arxiv.org/pdf/2010.12496)
- MRLA: fixing the history coefficient to a constant (λ_o = 1) drops ImageNet top-1 from 77.7 to 77.1, near "no history term" (77.0). — [arXiv HTML](https://arxiv.org/html/2302.03985v5)
- Momentum ResNet (velocity state across depth, scalar momentum) reports similar accuracy to ResNet on CIFAR-10/100 and ImageNet. — [PMLR](https://proceedings.mlr.press/v139/sander21a.html)
- In RLA's ImageNet ablation, removing information flow from the aggregated state back into the main path loses most of the gain (23.42 vs 22.83, baseline 24.70). — [arXiv HTML](https://arxiv.org/html/2110.11852v1)

### Inferences
- He et al.'s result explains why our learned β tends toward patterns that keep an effective identity path. In our design (1−β)x + βM keeps the total shortcut weight at 1 only if M ≈ x. A shortcut scaled below 1 is known to hurt optimization, so a fixed η = β = 0.5 may trade gain against signal attenuation. Caveat: our M is a convex mix of earlier inputs, not a scaled-down copy, so the analogy is partial.
- The pattern "network relies heavily on the mechanism, yet accuracy does not change" is consistent with FractalNet and Momentum-ResNet. In both, different routing or state structures reach the same accuracy. Reliance shows that the network uses whatever path it is given, not that the path helps.
- For positioning, our study is the controlled, multi-seed, parameter-matched version of the "constant/scalar weight" rows that appear only as single-run ablations in DSNet and MRLA.

### Gaps
- No paper was found that tests learned scalar weights on earlier-block inputs (an EMA or two-skip average) in CIFAR ResNets with multiple seeds and reports no gain. No reproducibility study of RLA, MRLA or DIANet was found.
- Transformer-side work on the same idea (e.g. DenseFormer, weighted averages of earlier layer outputs) is outside this CNN scope and was not searched.
- Not searched: 2025-2026 CNN layer-aggregation papers beyond the ELA and KCLA titles above, and SE-style gating applied to shortcuts specifically.
