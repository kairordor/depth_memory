# Reliance vs. benefit, and statistics of CIFAR architecture comparisons (for the depth-memory study)

Context: CIFAR ResNet-32 + within-image depth memory in the shortcut. Trained memory models lose 21.6-77.1 pp when the
memory read is bypassed at test time and up to 82.8 pp when memories are shuffled across images, yet a ResNet trained
without memory reaches the same accuracy (paired differences -0.51 to +0.36 pp; seed SD 0.1-1.0 pp; 5 paired seeds;
TOST +-0.5 pp; Holm over 19 cells). Notes compiled 2026-12-17. Search budget was ~20 tool calls, so some exact figures
are listed as gaps rather than guessed.

## (a) Is "reliance is not benefit" supported by the ablation / lesion literature?

### Takeaway
Yes, strongly. A consistent line of work says that a test-time lesion of a trained component measures how much the
*trained solution* is organised around that component (plus distribution shift), not whether the component is needed
to *reach* that accuracy. Retrain-after-removal (ROAR), "train from scratch" pruning results, normalization-free
ResNets and layer-pruning of LLMs all show large lesion effects coexisting with "retraining without it matches". No
paper found contradicts our reading; the closest to a counter-view is Morcos et al., who use ablation sensitivity as
a (negative) signal about generalization, not as evidence of benefit.

### Cited Findings
Residual lesion studies
- Veit, Wilber & Belongie, "Residual Networks Behave Like Ensembles of Relatively Shallow Networks", NeurIPS 2016,
  arXiv:1605.06431. On CIFAR-10 with a 110-layer ResNet (54 modules): "deleting individual modules from residual
  networks has a minimal impact on performance"; "Removing downsampling blocks does have a modest impact"; in contrast
  "VGG performance drops to random chance when any one of its layers is deleted". Performance "only drops slightly up
  to the removal of 10 residual modules", with "a severe drop" at 20. Most gradient in ResNet-110 comes from paths
  only 10-34 layers deep. Exact error values are only in figures. — [arXiv 1605.06431](https://ar5iv.labs.arxiv.org/html/1605.06431)
- Directly relevant contrast: in Veit et al. the identity path makes single-block lesions cheap; in our network the
  memory read *is part of the shortcut*, so bypassing it changes the carried signal at every block, closer to their
  VGG case or their 20-module deletion. (Inference from the above, see Inferences.)

Large lesion effect, but the component is not needed: LLM layer redundancy
- Gromov et al., "The Unreasonable Ineffectiveness of the Deeper Layers", ICLR 2025, arXiv:2403.17887: for
  Llama-2-70B "up to roughly half of the layers" can be removed before QA performance collapses, after choosing the
  block by angular distance and "healing" with a small parameter-efficient fine-tune. The authors read this as
  pretraining not fully exploiting deep layers. — [arXiv 2403.17887](https://arxiv.org/abs/2403.17887)
- (ShortGPT, Men et al. 2024, arXiv:2403.03853, makes a similar layer-redundancy claim; my search did not return it,
  so its numbers are not verified here.)

Ablation effects reflect co-adaptation / distribution shift / self-repair
- McGrath et al., "The Hydra Effect: Emergent Self-repair in Language Model Computations", arXiv:2307.15771 (DeepMind,
  2023): ablating one attention layer causes a later layer to compensate; late MLPs downregulate the max-likelihood
  token; present even in models trained without dropout. Implication: single-ablation effect sizes are not a faithful
  measure of a component's contribution. — [arXiv 2307.15771](https://arxiv.org/abs/2307.15771)
- Rushing & Nanda, "Explorations of Self-Repair in Language Models", ICML 2024 (PMLR 235:42836-42855),
  arXiv:2402.15390: self-repair occurs across the full pretraining distribution for single-head ablations, is
  "imperfect and noisy"; final-LayerNorm rescaling can repair up to 30% of the direct effect; Anti-Erasure neurons.
  — [arXiv 2402.15390](https://arxiv.org/abs/2402.15390)
- Heimersheim & Nanda, "How to use and interpret activation patching", arXiv:2404.15255 (2024): zero ablation is
  contrasted with patching (resample) which controls what information changes; best practice is to choose the
  replacement distribution deliberately. Related: Makelov et al. show subspace patching can activate dormant
  pathways (intervention artefact). — [arXiv 2404.15255](https://arxiv.org/html/2404.15255v1)
- Li & Janson, "Optimal ablation for interpretability", NeurIPS 2024 spotlight, arXiv:2409.09951: proposes setting a
  component to the constant that minimises expected loss of the ablated model, arguing zero/mean/noise ablations
  inflate importance by pushing the model off-distribution; OA gives smaller, lower-loss circuits.
  — [arXiv 2409.09951](https://arxiv.org/abs/2409.09951); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c55e6792923cc16fd6ed5c3f672420a5-Abstract.html)
- Morcos, Barrett, Rabinowitz & Botvinick, "On the importance of single directions for generalization", ICLR 2018,
  arXiv:1803.06959: networks that generalize *better* rely *less* on single directions; memorizing networks rely more;
  BatchNorm discourages single-direction reliance; class selectivity is a weak/negative predictor of ablation impact
  (Spearman 0.095 MNIST MLP; -0.428 CIFAR-10 CNN). So ablation sensitivity is, if anything, anti-correlated with
  quality. — [arXiv 1803.06959](https://arxiv.org/abs/1803.06959)

Retrain-after-removal: the correct test of "is it needed"
- Hooker, Erhan, Kindermans & Kim, "A Benchmark for Interpretability Methods in Deep Neural Networks" (ROAR),
  NeurIPS 2019, arXiv:1806.10758: removing features and re-scoring the *already-trained* model confounds information
  loss with distribution shift, so they retrain from scratch after removal. Many attribution methods were no better
  than random under ROAR. — [arXiv 1806.10758](https://arxiv.org/abs/1806.10758)
- Liu, Sun, Zhou, Huang & Darrell, "Rethinking the Value of Network Pruning", ICLR 2019, arXiv:1810.05270: training
  the pruned target architecture from scratch matches or beats prune+fine-tune; the value of pruning lies in the
  architecture, not in "important" inherited weights; lottery-ticket init gives no gain over random init at the
  optimal learning rate. — [arXiv 1810.05270](https://arxiv.org/abs/1810.05270)
- Zhang, Dauphin & Ma, "Fixup Initialization: Residual Learning Without Normalization", ICLR 2019, arXiv:1901.09321:
  ResNets trained without BatchNorm (rescaled init) match a tuned BN baseline on CIFAR-10 (Wide-ResNet) and train
  stably to 10,000 layers. A BN-trained ResNet cannot run with BN removed at test time, yet BN is not necessary to
  reach the accuracy. Exact error rates not extracted. — [arXiv 1901.09321](https://arxiv.org/abs/1901.09321)

### Inferences
- Our pattern (huge bypass/shuffle drop + no accuracy gain vs. retrained ResNet) is exactly the ROAR/"rethinking
  pruning"/Fixup pattern: test-time removal measures co-adaptation of the trained weights; "retrain without it" (our
  ResNet arm) measures necessity. The literature supports the paper's headline claim; it is a known principle, so the
  contribution should be framed as a clean, quantified instance in an architecture-design setting, not as a new idea.
- The shuffle-across-images control is in the spirit of resample ablation (Heimersheim & Nanda), which is preferable
  to zero ablation; but a shuffled memory is still off-distribution in magnitude-matched-but-wrong-content form. The
  bypass (beta=0) is a zero-style ablation. Optimal ablation (Li & Janson) would be a stronger third intervention:
  replace M with a learned constant / per-block mean and report the drop; if the drop stays large, it is evidence of
  instance-specific information flow, not just off-distribution shock.
- Missing intervention that the literature suggests: a short "heal" fine-tune after bypass (Gromov et al.), or
  bypass during the last epochs. If a few hundred steps recover the ResNet-level accuracy, that directly shows the
  reliance is cheap co-adaptation.
- Veit's ensemble view predicts small lesion effects for *residual* components; our big drops are consistent because
  the memory read sits on the shortcut (the path that carries the ensemble), so our lesion is closer to deleting part
  of the identity path. Worth saying explicitly so reviewers don't read it as a contradiction of Veit.
- No source was found that contradicts "reliance is not benefit". Morcos et al. points the other way only in the
  sense that *more* reliance on narrow structure correlates with *worse* generalization.

### Gaps
- Exact Veit et al. error numbers (in figures only); exact Fixup CIFAR error rates; ShortGPT numbers — not verified.
- Greff, Srivastava & Schmidhuber 2017 ("Highway and Residual Networks learn Unrolled Iterative Estimation",
  arXiv:1612.07771) lesion results and Chughtai et al. were not fetched; cited only by memory, not verified here.
- Found no paper that tests a *depth-memory / cross-block state* with both lesion and retrain-without controls.

## (b) How should CIFAR architecture comparisons be run statistically?

### Takeaway
Variance studies show seed/data-order/data-split noise on CIFAR is of the same order as typical architecture-tweak
gains (a few tenths of a pp), and tuned baselines erase many reported gains. 5 paired seeds can detect only ~0.5-0.8 pp
effects and certify equivalence at +-0.5 pp only in low-variance cells; our TOST + paired design is above the field's
norm but under-powered for 0.3 pp.

### Cited Findings
Variance in benchmarks
- Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks", MLSys 2021, arXiv:2103.03098
  (incl. CIFAR-10 VGG11): "Bootstrapping data stands out as the most important source of variance"; initialization
  variance "generally is less than 50% of the variance of bootstrap"; hyperparameter choice "induces a sizable amount
  of variance"; benchmark variance is "on the order of magnitude of the individual increments" on paperswithcode;
  "Improvements smaller than this variance observed on a given test set will not generalize." Recommends randomizing
  as many sources as possible, using P(A>B) with threshold gamma = 0.75, which "leads to a reasonable sample size of
  29" runs (alpha = beta = 0.05). — [arXiv 2103.03098](https://ar5iv.labs.arxiv.org/html/2103.03098)
- Picard, "torch.manual_seed(3407) is all you need", arXiv:2109.08203: up to 10,000 seeds on a fast CIFAR-10 ResNet;
  on 500 seeds with longer training, mean 90.70%, SD 0.20%, range 90.14-91.41% (spread ~1.3 pp); reported max
  seed-induced difference ~1.82 pp on CIFAR-10, ~0.5% on ImageNet; easy to find outlier seeds.
  — [arXiv 2109.08203](https://arxiv.org/abs/2109.08203)
- Dodge et al., "Show Your Work", EMNLP 2019, arXiv:1909.03004: report expected validation performance vs. tuning
  budget; some published comparisons flip with more or less compute. — [arXiv 1909.03004](https://arxiv.org/abs/1909.03004)

Baseline-tuning critiques
- Melis, Dyer & Blunsom, "On the State of the Art of Evaluation in Neural Language Models", ICLR 2018,
  arXiv:1707.05589: with large-scale black-box tuning, properly regularised standard LSTMs outperform newer
  architectures. — [arXiv 1707.05589](https://arxiv.org/abs/1707.05589)
- Musgrave, Belongie & Lim, "A Metric Learning Reality Check", ECCV 2020, arXiv:2003.08505: methodological flaws in
  many papers; improvements over 13 years "marginal at best". — [arXiv 2003.08505](https://arxiv.org/abs/2003.08505)
- Bello et al., "Revisiting ResNets", NeurIPS 2021, arXiv:2103.07579: training changes alone take a canonical ResNet
  from 79.0% to 82.2% top-1 (+3.2) on ImageNet. — [arXiv 2103.07579](https://arxiv.org/abs/2103.07579)
- Wightman, Touvron & Jegou, "ResNet strikes back", arXiv:2110.00476: vanilla ResNet-50 reaches 80.4% top-1 on
  ImageNet at 224 px with an improved recipe (no extra data/distillation); variants like SE-ResNet-50 usually gain
  under the same recipe. — [arXiv 2110.00476](https://arxiv.org/abs/2110.00476)

Equivalence testing in ML
- Knopov & Shvai, "Equivalence testing and run-count design for stochastic machine-learning experiments",
  arXiv:2610.23700 (Oct 2026, preprint): TOST with a pre-specified margin plus closed-form runs-per-arm; for a 0.01
  AUROC margin at 80% power it needs 12 runs per method "even under exact equality"; with two runs per method
  equivalence is certified with probability "near three per cent"; validated on a thousand-seed CIFAR-10 zoo;
  recommends an upper confidence bound on pilot variance to avoid undersizing. — [arXiv 2610.23700](https://arxiv.org/abs/2610.23700)
- Several other 2026 preprints apply paired-seed TOST with 90% CIs (e.g. arXiv:2601.21624 recommends >=5 paired seeds
  on small benchmarks); found by search only, not read, low confidence. — [arXiv 2601.21624](https://arxiv.org/pdf/2601.21624)

### Inferences (own calculations, not from a source)
- Paired 5-seed TOST: 90% CI half-width = t(0.95,4)*SDd/sqrt(5) = 0.95*SDd. Equivalence within +-0.5 pp is possible
  only if SDd (SD of paired differences) < ~0.52 pp even with a true difference of zero. With per-arm seed SD 0.1-1.0
  pp, SDd is roughly 0.14-1.4 pp if pairing gives little correlation, so high-variance cells (batch 16, CIFAR-100)
  are expected to come out "inconclusive" by design, not by evidence.
- Minimum detectable effect (paired t, two-sided alpha 0.05, power 0.8, n=5): ~1.66*SDd, i.e. ~0.5 pp at SDd 0.3,
  ~0.8 pp at SDd 0.5. Detecting 0.3 pp needs about n = ((1.96+0.84)*SDd/0.3)^2 + ~2: ~10 seeds at SDd 0.3, ~24 at
  SDd 0.5, consistent with Bouthillier's ~29.
- Our +0.73 pp "pattern-as-fixed-design" result being "partly because ResNet is weaker on those seeds" is precisely
  Picard's/Bouthillier's warning; re-using the same 5 seeds for selection and confirmation is a selection effect.
- The baseline critiques cut in our favour: we compare against the same ResNet under identical recipe, which is
  fairer than most tweak papers. Gap: only one recipe (no LR/WD sweep per arm), so a tuned-per-arm comparison
  (Dodge-style budget curve) could still change conclusions; data-split resampling (Bouthillier's largest source) is
  not varied.
- Holm over 19 cells controls FWER but lowers power further; with 6/19 cells' CI above zero but none Holm-significant,
  a hierarchical/meta-analytic pooled estimate across cells (random effects) would be the more informative summary.

### Gaps
- Gundersen et al. reproducibility papers and reported per-architecture CIFAR ResNet-20/32/56 seed SDs from a
  dedicated source were not retrieved; only Picard's 0.20 pp SD (different net/recipe) is verified.
- Exact per-source SD values from Bouthillier (figures only) and its paperswithcode fraction were not extractable.
- No retrieved paper quantifies "what fraction of CIFAR architecture-tweak gains vanish with tuned baselines";
  Melis/Musgrave/Bello are qualitative or domain-specific (LM, metric learning, ImageNet).
