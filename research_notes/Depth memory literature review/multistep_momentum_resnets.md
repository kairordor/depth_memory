# Residual networks as multistep / momentum integrators (related work for the depth-memory study)

Notes written 2026-12-17. Our mapping, used throughout: with η = 1 our block is
x_{l+1} = F(x_l) + (1−β)x_l + βx_{l−1}, which is exactly LM-ResNet's
u_{n+1} = (1−k_n)u_n + k_n u_{n−1} + f(u_n) with **k_n ≡ β**. With η < 1 our M is an EMA over all
earlier block inputs, so the read mixes in older inputs with geometrically decaying weight. That is
closer to DenseFormer's learned depth-weighted average or a fractional/"long-memory" scheme than to
a strict two-step method.

## Q1. LM-ResNet (the most important prior work): numbers, setup, learned k_n, and how it compares to ours

### Takeaway
LM-ResNet's learned k_n pattern matches ours: k_n is mostly in (−1, 1) and turns negative and close to −1 in the late layers. That is the same "S ≈ 2x − M" extrapolating (high-pass) shortcut we see. Their accuracy gains, however, come from single runs with no seeds or error bars, are compared against baselines copied from other papers, and are confounded with pre-activation. On CIFAR-10 at our depth (32 layers) the claimed gain is 0.33 pp, which is inside our ±0.5 pp seed noise. So their numbers do not contradict our null result.

### Cited findings
- **Citation.** Yiping Lu, Aoxiao Zhong, Quanzheng Li, Bin Dong, "Beyond Finite Layer Neural Networks: Bridging Deep Architectures and Numerical Differential Equations," ICML 2018 (PMLR 80); arXiv:1710.10121 — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Rule.** u_{n+1} = (1−k_n)u_n + k_n u_{n−1} + f(u_n), with k_n ∈ ℝ a trainable scalar per layer. The authors say the midpoint and leapfrog networks of Chang et al. (2017) are special cases. It is a two-step method for u_t = f(u) — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Initialization of k_n.** "initialized by random sampling from U[−0.1, 0]", i.e. biased slightly negative from the start. Our β starts at 0.5 (fixed) or at a sigmoid/tanh parameterization — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Training setup (CIFAR).** Standard pad-4 crop + flip augmentation; bn-relu-conv-bn-relu-conv blocks (bottleneck for LM-ResNet164 and LM-ResNeXt); SGD, batch 128, momentum 0.9, wd 1e-4 (5e-4 for LM-ResNeXt); lr 0.1, divided by 10 at 80/120 epochs with a stop at 160 (CIFAR-10), or at 150/225 with a stop at 300 (CIFAR-100). ImageNet: batch 256, wd 1e-4 — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **CIFAR-10 test error, Table 2 (ResNet baseline = He et al. 2015b numbers, post-activation; LM-ResNet = pre-act, own runs):**
  - 20 layers: 8.75 → 8.33 (−0.42 pp)
  - 32 layers: 7.51 → 7.18 (−0.33 pp)
  - 44 layers: 7.17 → 6.66 (−0.51 pp)
  - 56 layers: 6.97 → 6.31 (−0.66 pp)
  - Params equal (0.27M / 0.46M / 0.66M / 0.85M) — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **CIFAR-100 test error, Table 2:**
  - LM-ResNet-110 (pre-act): 25.87, vs ResNet-110 (pre-act) 27.76. That baseline is taken from Huang et al. 2016b (the stochastic-depth paper).
  - LM-ResNet-164: 22.90, vs 24.33 (He et al. 2016). The paper also notes this is comparable to ResNet-1001 at 22.71.
  - LM-ResNeXt29 (8×64d) 17.49 vs ResNeXt 17.77 (Xie et al.). LM-ResNeXt29 (16×64d) 16.79 vs their own re-implementation of ResNeXt 16×64d pre-act at 17.65 (Xie et al. report 17.31) — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **ImageNet top-1/top-5, Table 3.** LM-ResNet-50: 23.8/7.0 vs ResNet-50 24.7/7.8. LM-ResNet-101: 22.6/6.4 vs ResNet-101 23.6/7.1. The ResNet numbers are "obtained from https://github.com/KaimingHe/deep-residual-networks", i.e. not retrained by the authors — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Compression claim.** LM-ResNet-56 ≈ ResNet-110 on CIFAR-10, LM-ResNet-164 ≈ ResNet-1001 on CIFAR-100, and LM-ResNet-50 ≈ ResNet-101 on ImageNet. From this they claim the method can "compress (> 50%)" ResNets — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Learned k_n (Fig. 4, CIFAR-100).** "most of the coefficients are lying in (−1, 1)", and "the network is indeed accelerating at the end of the dynamic, for the learned parameters {k_n} are negative and close to −1". The stated stability condition, for gradient-flow dynamics, is −1 ≤ k_n ≤ 1 — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Their explanation (modified equation).** (1+k_n)u̇ + (1−k_n)(Δt/2)ü = f(u). For k_n ≤ 0 the second-order term ("acceleration") is larger than for forward Euler. This is a post-hoc motivation, not a tested mechanism — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Stochastic depth, Table 4, CIFAR-10.** LM-ResNet-56 + stochastic depth 5.14 vs the authors' own pre-act ResNet-56 + stochastic depth 5.55 (the only same-lab baseline, a 0.41 pp gap). LM-ResNet-110 + stochastic depth 4.80 vs Huang et al. ResNet-110 + stochastic depth 5.25 and ResNet-1202 + stochastic depth 4.91. Training ran for 500 epochs — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Pre-activation is a confound of about the same size as the gains.** The same Table 4 lists ResNet-110 at 6.61 (original) vs 6.37 (pre-act, He et al. 2016): 0.24 pp from pre-activation alone. The CIFAR-10 LM rows (pre-act) are compared against post-act baselines — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **No seeds or error bars.** The paper reports no number of runs, seeds, means, SDs or error bars; every table entry is a single number. We checked the full extracted text — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **For scale, seed noise in a comparable setup.** Momentum ResNets report CIFAR-10 SD ±0.06–0.13 and CIFAR-100 SD ±0.18–0.42 over 10 runs, at ~95 % / ~76 % accuracy — [Sander et al., ICML 2021 text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt)
- **Reproductions.** We found no independent reproduction of LM-ResNet's accuracy and no third-party report of learned k_n. A code repo "2prime/LM-ResNet" exists; its framework and results were not verified — [relatedrepos listing](https://relatedrepos.com/gh/2prime/LM-ResNet); [search summary of secondary sources](https://arxiv.org/pdf/2510.09685)
- **Later citations repeat the claims without retesting them.** A 2025 survey restates the rule and notes that k_n = 0 gives a ResNet. A medical-imaging review repeats the "50–90 % depth reduction" claim — [survey arXiv:2510.09685](https://arxiv.org/pdf/2510.09685); [review arXiv:1906.10643](https://arxiv.org/pdf/1906.10643)

### Inferences
- **The coefficient pattern agrees with ours.** With k_n ≡ β, their late-layer k_n ≈ −1 gives u_{n+1} ≈ 2u_n − u_{n−1} + f, an extrapolating, high-pass shortcut. That is the same as our negative β ("S ≈ 2x − M") in some blocks. Our β → +1 in other blocks gives u_{n+1} ≈ u_{n−1} + f(u_n): a leapfrog-type skip from the earlier input, which LM-ResNet names as a special case. Their Fig. 4 is only described as "mostly in (−1, 1)", so we cannot tell from the text whether any k_n reached +1.
- **Their initialization may have steered the pattern.** k_n starts in U[−0.1, 0], already on the negative side. Our learned β arrived at negative values from a different start, which makes the shared "negative late" pattern more likely to reflect the task than the initialization.
- **The size of their gains does not contradict us.** Their CIFAR-10 ResNet-32 gain (0.33 pp) is single-run, uses a borrowed post-act baseline and comes with a pre-act change worth about 0.24 pp on its own. It is fully compatible with our ±0.5 pp null at ResNet-32. Their larger CIFAR-100 gains (1.4–1.9 pp at 110/164 layers) are the strongest claim. Even there the baselines are copied from other papers, the LM side uses 300 epochs, and there are no error bars. Our CIFAR-100 ResNet-110 result (−0.44 pp for learned) is the most direct counter-evidence to that row.
- **Training-budget differences.** They used SGD with lr steps (160/300 epochs) and data augmentation; we should state our own optimizer and budget next to theirs. Gains that only appear with long SGD schedules and augmentation would be a scope difference, not a contradiction.
- **Difference in kind.** Our η < 1 EMA mixes in all earlier inputs, while LM-ResNet uses only u_{n−1}. Our η = 1 ablation (if run) is the exact LM-ResNet replication cell.

### Gaps
- The exact per-layer k_n values in LM-ResNet's Fig. 4 are only in the figure. The text gives "mostly in (−1, 1)" and "negative, close to −1 at the end"; we did not digitize the figure.
- It is unclear whether the ICML camera-ready differs from arXiv v1–v3 in numbers. We used the current arXiv PDF.
- We found no independent CIFAR reproduction with seeds, no GitHub issue thread and no OpenReview critique.

## Q2. What do momentum / multistep / high-order / long-memory variants claim history buys?

### Takeaway
The best-controlled paper in this family, Momentum ResNets (10 runs per model), finds **no accuracy gain**. ResNet is equal or slightly better on CIFAR-100 (76.86 vs 76.39/76.38), and the paper's selling point is memory (invertibility), not accuracy. Accuracy claims in the rest of the family (LM-ResNet, RK-Nets, Fractional-DNN, Heavy-Ball NODE, Momentum Transformer) are mostly single-run, or are framed as efficiency or stability gains. Clear accuracy gains with seeds show up mainly in deep Transformers with learned unconstrained cross-depth weights (DenseFormer), where the learned weights include **negative** weights on early representations.

### Cited findings
- **Momentum ResNets.** Michael E. Sander, Pierre Ablin, Mathieu Blondel, Gabriel Peyré, "Momentum Residual Neural Networks," ICML 2021; arXiv:2102.07870.
  - Rule: v_{n+1} = γv_n + (1−γ)f(x_n); x_{n+1} = x_n + v_{n+1}. It is invertible, so activations need not be stored.
  - γ = 0.9 in the experiments — [arXiv abs](https://arxiv.org/abs/2102.07870); [ICML text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt)
- **Momentum ResNets, CIFAR (Table 2, 10 runs).**
  - CIFAR-10: Momentum (v₀=0) 95.10 ± 0.13, Momentum (v₀=f(x₀)) 95.18 ± 0.06, ResNet 95.15 ± 0.12.
  - CIFAR-100: Momentum 76.39 ± 0.18 / 76.38 ± 0.42, ResNet 76.86 ± 0.25.
  - On CIFAR-100 ResNet is about 0.5 pp better — [ICML text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt)
- **Momentum ResNets, ImageNet depth 101.** About 22 % top-1 error for ResNet vs about 23 % for the invertible models; the authors call this "comparable" — [ICML text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt)
- **Momentum ResNets on γ.**
  - "the choice of γ has a limited impact on accuracy".
  - Learning γ "does not affect the accuracy". They fixed γ because learning it breaks the memory trick.
  - Changing γ at test time costs at most 3 %.
  - The claimed benefit is memory: O((1−γ)·k·d·n_batch) vs O(k·d·n_batch), and larger batches before OOM on ImageNet ResNet-152 and CIFAR-10 depth 1201.
  - Theory claim: momentum lets them represent any linear map up to a multiplicative factor, which ResNets cannot — [ICML text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt); [arXiv abs](https://arxiv.org/abs/2102.07870)
- **Momentum ResNets, continuous (ODE) version.** The second-order model beats the first-order one mainly "when the number of channels is small" — [ICML text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt)
- **Network-to-scheme mapping (LM-ResNet Table 1).** ResNet/ResNeXt = forward Euler; PolyNet ≈ backward Euler; FractalNet = Runge–Kutta; RevNet = forward Euler on a coupled system — [LM-ResNet arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **RK-Nets / RKCNN.** Mai Zhu, Bo Chang, Chong Fu, "Convolutional Neural Networks combined with Runge-Kutta Methods," Neural Computing and Applications 2022 (doi 10.1007/s00521-022-07785-2); arXiv:1802.08831 (an ICLR 2019 submission, listed as RKCNN).
  - Claims "higher accuracy with much fewer resources" than other dynamical-system models; superior on CIFAR-10, on par on CIFAR-100/SVHN/ImageNet.
  - We did not retrieve exact numbers — [arXiv abs](https://arxiv.org/abs/1802.08831); [search summary](https://paperswithcode.com/paper/convolutional-neural-networks-combined-with)
- **Fractional-DNN.** Harbir Antil, Ratna Khatri, Rainald Löhner, Deepanshu Verma, "Fractional Deep Neural Network via Constrained Optimization," arXiv:2004.00719 (2020).
  - A time-discretized fractional ODE in which "all the layers are connected to one another, with an appropriate scaling". This is a long-memory analogue of our EMA.
  - Claimed benefits: less vanishing gradient through the memory effect, and better handling of non-smooth data. Evaluated on small classification datasets, not CIFAR-scale CNNs — [arXiv abs](https://arxiv.org/abs/2004.00719v1)
- **FOCNet.** Xixi Jia et al., "FOCNet: A Fractional Optimal Control Network for Image Denoising," CVPR 2019. Fractional-order long-term memory across layers, applied to denoising, not classification — [CVF PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Jia_FOCNet_A_Fractional_Optimal_Control_Network_for_Image_Denoising_CVPR_2019_paper.pdf)
- **Heavy-Ball Neural ODEs.** Hedi Xia, Vai Suliafu, Hangjie Ji, Tan Nguyen, Andrea Bertozzi, Stanley Osher, Bao Wang, NeurIPS 2021; arXiv:2110.04840.
  - Claimed benefits: a second-order damped ODE gives fewer function evaluations (speed) and better long-term dependencies in sequences. Efficiency, not CNN accuracy, is the headline.
  - A follow-up (AdamNODEs, arXiv:2207.06066) reports that momentum acceleration can grow too fast and cause blow-up — [NeurIPS abstract](https://proceedings.neurips.cc/paper/2021/hash/9a86d531e19ec6f5937ad1373bb118bd-Abstract.html); [AdamNODEs](https://arxiv.org/pdf/2207.06066)
- **Momentum Transformer.** Tan Nguyen et al., "Momentum Transformer: Closing the Performance Gap Between Self-attention and Its Linearization," MSML 2022 (PMLR 190); arXiv:2208.00579. It replaces the residual connection with a momentum connection in linear Transformers and reports gains over other linear Transformers. An adaptive-momentum variant removes the momentum search — [PMLR](https://proceedings.mlr.press/v190/nguyen22a.html)
- **Momentum Streams / TMMFormer.** Jingchu Gai, Nai-Chieh Huang, Jiayun Wu, "Momentum Streams for Optimizer-Inspired Transformers," arXiv:2605.24425 (May 2026, preprint).
  - Reads the residual update as an optimizer step and tests triple-momentum, Adam, Muon and SOAP variants. Triple-momentum gives the lowest validation loss under matched compute; an ablation credits momentum, not preconditioning.
  - The abstract page gives no effect sizes or seeds — [arXiv abs](https://arxiv.org/abs/2605.24425)
- **DenseFormer.** Matteo Pagliardini, Amirkeivan Mohtashami, François Fleuret, Martin Jaggi, "DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging," NeurIPS 2024; arXiv:2402.02622.
  - Rule: Y_i = Σ_{j≤i} α_{ij}X_j with unconstrained learned scalars.
  - OpenWebText2 perplexity, 3 seeds: 48 blocks 18.61 (0.02) → 17.84 (0.00); 72 blocks 17.82 (0.04) → 17.12 (0.02).
  - Simple learned scalar "skips with gains" give only 18.61 → 18.45.
  - Learned weights are "very consistent across seeds". The weight on the input embedding is positive in early layers and **negative in later layers**, and the final layers aggregate all earlier ones — [arXiv HTML v2](https://arxiv.org/html/2402.02622v2)
- **Hyper-Connections.** Defa Zhu et al. (ByteDance Seed), "Hyper-Connections," ICLR 2025; arXiv:2409.19606. Learnable depth- and width-connections replacing residuals. LLM pretraining converges 1.8× faster than the baseline, the advantage holds at 500B tokens, and "similar improvements" are reported on vision tasks. No independent replication was found — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f1e8ff97057e0c3f6bcb7018c78d4df1-Abstract-Conference.html)
- **Unrolled iterative estimation.** Klaus Greff, Rupesh K. Srivastava, Jürgen Schmidhuber, "Highway and Residual Networks learn Unrolled Iterative Estimation," ICLR 2017; arXiv:1612.07771.
  - Successive blocks in a stage refine estimates of the same features rather than computing new representations. This explains robustness to removing layers.
  - Experiments described as preliminary (ImageNet Highway vs Residual) — [arXiv](https://arxiv.org/abs/1612.07771v1); [mlanthology](https://mlanthology.org/iclr/2017/greff2017iclr-highway)
- **ODE view under question.** Alain-Sam Cohen, Rama Cont, Alain Rossier, Renyuan Xu, "Scaling Properties of Deep Residual Networks," ICML 2021; arXiv:2105.12245.
  - Trained ResNet weights often do not converge to a smooth function of depth.
  - Depending on the architecture (e.g. activation smoothness) the limit is an ODE, an SDE or neither, which "cast[s] doubts on the validity of the neural ODE model" for deep ResNets.
  - Follow-up: arXiv:2212.08199 — [PMLR](https://proceedings.mlr.press/v139/cohen21b.html); [arXiv](https://arxiv.org/abs/2105.12245)

### Inferences
- **What history is claimed to buy, by paper:**
  - Accuracy at equal parameters: LM-ResNet, RK-Nets, DenseFormer, Hyper-Connections.
  - Fewer layers for the same accuracy: LM-ResNet's ">50 %", DenseFormer's 48 ≈ 72 blocks.
  - Memory / invertibility: Momentum ResNets.
  - Fewer function evaluations and long-range dependencies: HBNODE.
  - Vanishing gradients and stability: Fractional-DNN, and the stability motivation in LM-ResNet.
  - None in this family claims robustness to input noise as the main result.
- **Accuracy claims seem to depend on rigour.** The paper with 10-run error bars on CIFAR CNNs (Momentum ResNets) finds no gain, which agrees with our null. The CNN accuracy claims (LM-ResNet, RK-Nets) are single-run.
- **Where seeded gains appear, the cross-depth weights are richer than ours.** DenseFormer reports seeded gains with many unconstrained weights per block, in deep Transformers. Its own "skips with gains" control (one learned scalar per skip, closest to our 2 scalars per block) gives much less. Our 2-scalar design may be too weak to help, and DenseFormer's control is consistent with that.
- **DenseFormer's sign pattern resembles ours.** Later layers learn negative weights on early representations, which is a subtraction or high-pass of history. Together with LM-ResNet's k_n ≈ −1, this suggests our sign-flip finding is a recurring property of learned cross-depth shortcuts, not an artefact.
- **Reliance is to be expected.** Greff et al.'s iterative-estimation view and Cohen et al.'s non-ODE scaling both imply that deleting or resetting a learned shortcut path changes the input distribution of later blocks. A large intervention drop (our 21.6–77.1 pp) is therefore expected even when the path adds no accuracy; this supports our "reliance ≠ benefit" reading.

### Gaps
- Exact CIFAR numbers for RK-Nets and Fractional-DNN were not retrieved.
- The HO-ResNet / "high-order ResNet" literature was not located under that name. Nesterov-ResNet CNN papers with seeded CIFAR results were not found in this pass.
- MomentumRNN (Nguyen et al., NeurIPS 2020) and the midpoint/leapfrog reversible nets (Chang et al., AAAI 2018, arXiv:1709.03698) are known to us but not verified here. Of the latter, only LM-ResNet's statement that they are special cases is sourced.
- PolyNet is covered only through LM-ResNet's scheme table.
- TMMFormer's and Hyper-Connections' effect sizes and seed counts were not extracted.

## Q3. Which settings show gains and which show none?

### Takeaway
Reported gains concentrate in three settings: very deep or wide models (CIFAR-100 ResNet-110/164, ResNeXt, 48–72-block Transformers); long SGD schedules (160–500 epochs); and comparisons against borrowed or differently configured baselines. Same-lab, multi-seed CNN comparisons on CIFAR at ResNet-scale depth (Momentum ResNets; our study) show differences inside about ±0.5 pp.

### Cited findings
- **LM-ResNet's gains grow with depth on CIFAR-10:** 0.42 / 0.33 / 0.51 / 0.66 pp at 20 / 32 / 44 / 56 layers. They are larger on CIFAR-100 at 110/164 layers (1.89 / 1.43 pp) and 0.9–1.0 pp top-1 on ImageNet. All single runs — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **LM-ResNet's only same-lab baseline is small.** The comparison with stochastic depth at 56 layers (both pre-act, 500 epochs) shows 5.55 → 5.14 (0.41 pp) — [arXiv PDF](https://arxiv.org/pdf/1710.10121)
- **Momentum ResNets: no gain on CIFAR-10 or CIFAR-100** (10 runs), and about 1 pp worse on ImageNet-101 — [ICML text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt)
- **DenseFormer: gains of about 0.7–0.8 perplexity at 48/72 blocks** (3 seeds). The gain shrinks slightly with depth (0.77 → 0.70); only two depths were tested — [arXiv HTML v2](https://arxiv.org/html/2402.02622v2)
- **Second-order ODE nets help mainly at small width** ("when the number of channels is small") — [ICML text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2021/momentum_residual_neural_networks__d61bcb74.txt)

### Inferences
- **Our setup is where we would expect little.** CIFAR ResNet-32/62/110 with 5 seeds and equal parameters falls in the regime where the only seeded CNN study (Momentum ResNets) also finds no gain. The one regime where LM-ResNet claims more than 1 pp (CIFAR-100, 110–164 layers, 300 epochs SGD) overlaps our ResNet-110 cell, where we see −0.44 pp. This is the most direct contradiction with prior work, and it comes with the caveats on baselines and seeds above.
- **Our linear-replacement result fits the small-width finding.** Our "cheap block" experiment (1×1 linear maps) is the closest test of Momentum ResNets' observation that momentum helps at small width. Our negative result there (memory shortcut never better than identity) does not support transferring that claim to CNN stages.
- **Gaps in our own study suggested by this literature:**
  - An exact LM-ResNet cell (η = 1, k_n init U[−0.1, 0], pre-act, SGD 160/300 epochs with augmentation) to tie our null directly to their claim.
  - A memory or invertibility angle (Momentum ResNets), which we do not measure.
  - A small-width or shallow regime test.
  - A richer cross-depth weighting (DenseFormer-style, per-source weights) to see whether the 2-scalar EMA is simply too constrained.
  - Reporting the sign of learned β per stage next to LM-ResNet's Fig. 4 and DenseFormer's Fig. 5.

### Gaps
- No reproducibility report (e.g. ML Reproducibility Challenge) on LM-ResNet or Momentum ResNets was found.
- No 2020–2026 paper adding multistep shortcuts to CIFAR CNNs with multi-seed statistics, other than Momentum ResNets, was found in this pass. The search was limited to about 15 tool calls.
