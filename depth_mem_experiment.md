<!--
depth_mem_experiment.md — progress report on compute_v1 ("can depth history reduce computation?"), two-column paper layout.
Written 2026-12-17 (Claude, jem's request). Read-only on all results. 2026-12-18 (Claude, jem's request: journal-level detail): added
input/notation, architecture, forward AND backward of every model (checked against autograd), expanded literature review and protocol;
Test A results filled (final); B and C partial, remaining items marked [[RESULT: ...]]. The PDF version is compute_v1/report_v1/compute_v1_report.pdf
(same content, typeset; built by report_v1/build_pdf.py from report_v1/data and report_v1/discussion.py).
Layout: each "##" section is one paper section and "$$...$$" are display equations, so the file converts to a two-column LaTeX/PDF
(pandoc -V classoption=twocolumn, or the paper_twocol_v1/build_pdf.py style) without edits.
-->

# Can Within-Image Depth History Reduce Computation in Residual CNNs?
## A progress report on the `compute_v1` pilot

**Jirayus Lapamnuaypol, Kenya Jin'no** — Tokyo City University
*Internal progress report, 17 December 2026; Test A results and partial B/C results added 18 December 2026. Not for submission. Numbers are validation unless marked "test".*

---

**Abstract.** Phases 1–4 of the depth-memory study showed that a within-image memory carried from block to block of a
residual CNN does not reliably raise accuracy, although trained networks come to rely on it heavily. This report asks a
different question: can the same depth history let a network **do less work** at equal accuracy? We test three routes.
(A) *History as a skip signal:* a training-free, per-image gate that skips block $l$ when the block input has changed little
relative to its recent history, applied to 30 trained ResNet-32 checkpoints and compared with a random skip at the same
realized rate, an oracle, and static and prior ranking baselines (similarity rank, lesion rank).
(B) *History as a substitute for a dropped block:* ResNet-32 trained with stochastic depth, with and without memory, against
ConvNet-AIG. (C) *History as a substitute for depth:* ResNet-20 with memory, LM-ResNet and Momentum ResNet against ResNet-20
and ResNet-32. For each route the Methods section derives, from the iterative-refinement and linear-multistep views of
residual networks, *why* history should help and *which assumption* has to hold, and Sec. 3.7 gives the forward and backward
computation of every model. **Outcome so far.** (A) The history gate beats a rate-matched random gate in 28 of 36 cells (up to
+10.7 pp, CIFAR-100 fixed memory) but only 2 of 36 survive Holm, and on CIFAR-10 ResNet it is *below* random by 5 pp; any untrained
skipping is costly (8–9 % fewer MACs cost 13–15 pp), and at equal MACs a static lesion ranking beats the gate by 10–27 pp because
the harm of a skip is mostly a property of the block, not of the image. (B, partial 8/9) Stochastic depth costs 0.65 pp at full depth
and moves the learned read toward the extrapolating $\beta=-1$ in most blocks, as predicted, except the last two. (C, partial 9/15)
ResNet-20 with memory is 0.5–0.65 pp below ResNet-20 and 1.8–2.0 pp below ResNet-32: history does not replace depth here.

---

## 1. Introduction

A residual block computes $x_{l+1}=\mathrm{ReLU}(F_l(x_l)+x_l)$. Each block therefore sees only its own input. Information from
earlier blocks reaches it only through the chain of additions. In earlier phases of this study we gave each block a second
input: a scalar-weighted exponential moving average (EMA) of the earlier block inputs of the same image, reset at every stage.
Over 150 core runs (CIFAR-10/100, ResNet-32, batch 16/32/128, five seeds) and deeper ResNet-62/110 controls, the memory
networks stayed within about ±0.5 pp of ResNet. No memory-versus-ResNet difference survived a Holm adjustment (6 of 19
CIFAR-100 cells had a 90 % CI above zero, +0.35 to +0.73 pp; minimum adjusted $p=0.08$). Yet switching the memory read off
cost 21.6–77.1 pp, and mixing memories across images cost up to 82.8 pp. The networks *rely* on the memory without being
*helped* by it. This is the retrain-versus-lesion distinction known from ROAR and network-pruning work [1, 2].

Accuracy is only one axis. The literature on adaptive computation shows that many residual blocks can be skipped per input
with little loss: a ResNet behaves like an ensemble of shallow paths [3], and a learned gate can skip 20–40 % of blocks per
image [4–6]. The question is therefore whether depth history is useful as **information about computation**. Three things it
could do:

1. **Signal.** If the representation has stopped changing across the last blocks, the next block probably adds little. The
   history then tells a gate, *before* the block runs, that it can be skipped (Test A).
2. **Substitute.** When a block is skipped, the memory shortcut still carries a summary of earlier inputs. Under a
   smooth-trajectory assumption, a negative read coefficient turns it into a first-order *estimate* of the missing residual
   (Sec. 3.4). A network trained to skip (stochastic depth) could learn to use this (Test B).
3. **Depth replacement.** In the linear-multistep reading of ResNets, a two-step update can reach a given accuracy with
   fewer steps than a one-step update. This is the stated motivation of LM-ResNet [7], which claims more than 50 % depth
   compression (Test C).

**Contributions of this report.** (i) For each route, a derivation of the conditions under which history should reduce
computation (Sec. 3). (ii) A pre-registered pilot protocol (`compute_v1/PROTOCOL.md`) with matched-compute controls and prior
baselines. (iii) Results of Test A on all 30 checkpoints (final) and partial pilot results on CIFAR-100 with three seeds for B and C
(Sec. 5). (v) The forward and backward computation of every model as implemented, with the derived gradients checked against autograd
(Sec. 3.7). (iv) A decision on which route, if any, deserves the full five-seed, two-dataset scale-up.

We state the prior expectation from our own data: trained 1×1 replacements with memory were never better than without
(CIFAR-100, 50 % replaced: −1.0 to −1.8 pp), and memory costs about 1.7–1.9× latency at batch 1 at equal MACs, because its
element-wise operations are not fused. A compute benefit therefore has to be large to survive.

---

## 2. Related work

**Residual networks as iterative refinement and as ensembles.** Greff et al. [8] read a stage of residual blocks as unrolled
iterative estimation of one representation. Jastrzębski et al. [9] show that later blocks mostly make small refinements:
$\|F_l(x_l)\|/\|x_l\|$ falls with depth. Veit et al. [3] delete single blocks of a trained ResNet-110 with little loss and read the
network as an ensemble of $2^N$ paths of mostly short length. Together these are the basis of Test A: if blocks refine, a
small recent change predicts a small next update. Cohen et al. [10] warn that the weights of trained ResNets often do *not*
vary smoothly with depth. That breaks the step from "the trajectory changes slowly" to "the next block does little", which
our gate needs (Sec. 3.3).

**Adaptive computation in CNNs.** ACT [11] and SACT [12] learn a halting score per position. SkipNet [4] learns per-block
skip gates with a hybrid of supervised and reinforcement learning. BlockDrop [5] uses a policy network that picks blocks for
the whole forward pass. ConvNet-AIG [6] places a small gate (pooled input → MLP → two logits) before each block, trains it
with Gumbel-softmax and a target-rate loss, and is the learned baseline in Test B. Early-exit networks (BranchyNet [13],
MSDNet [14]) reduce depth per image at the classifier rather than per block. All of these gates *learn* their decision. Test A
asks whether a *training-free* statistic of the depth history can make a useful decision.
The older root of this line is *conditional computation*: Bengio et al. [21] learn stochastic gates that switch parts of a network
off per input with policy gradients, and the straight-through estimator [22] and the Gumbel-softmax / Concrete relaxation [23, 24]
made discrete gates trainable by back-propagation; ConvNet-AIG is built on the latter. Early-exit and block-skipping designs are
surveyed by Han et al. [44]. CALM [42] stops computation per token when consecutive hidden states saturate (a per-input history
signal used for early exit), and LayerSkip [43] trains with layer dropout and an early-exit loss for self-speculative decoding.

**Training-free layer skipping.** In large language models, layers whose output is close to their input (high cosine
similarity) can be removed with little loss (ShortGPT [15]; after a short healing fine-tune even a large fraction of the deeper layers, Gromov et al. [41]), and similarity has been used for dynamic, per-input layer skipping
in self-speculative decoding (e.g. CLaSp [16]). We use the static version as the `simrank` baseline. The lesion ranking of
Veit et al. [3] (skip the blocks whose single removal hurts least) is the `lesionrank` baseline. We did not find a
training-free, *history-based* per-image skip gate for CNNs (search of Dec 17; Sec. 6 lists what is still to check).

**Stochastic depth and structured dropout.** Stochastic depth [17] drops whole residual branches per sample during training
with a survival probability that falls linearly with depth. It trains a network that tolerates missing blocks at test time.
LayerDrop [18] does the same for Transformers and uses it to prune layers at inference without fine-tuning. We use stochastic
depth to remove the train–test mismatch of Test A, and ask whether memory makes a dropped block cheaper to lose.

**Depth as time.** A residual block $x_{l+1}=x_l+hf(x_l)$ is one forward-Euler step of $\dot x=f(x)$. E [25] proposed to study
deep learning as the control of such dynamical systems; Haber and Ruthotto [26, 27] used the stability theory of numerical
integrators to design architectures whose forward propagation cannot blow up; Neural ODEs [28] take the continuous limit and
integrate with adaptive solvers. Sec. 3.2 uses exactly this stability theory for the history blocks.

**Feature reuse across depth.** DenseNet [29] concatenates all earlier feature maps of a stage, so every layer reads the whole
history at the price of growing width; deep layer aggregation [30] merges features of different depths through learned nodes;
recurrent layer aggregation (RLA) [31] keeps a small recurrent state along depth that every block reads and updates, the closest
design to our memory (ours has no learned transition and no extra channels); highway networks [32] gate the carry path. All of these
report accuracy gains while also changing width or capacity, and none uses the history to reduce computation.

**Cross-depth history in residual networks.** LM-ResNet [7] uses
$u_{n+1}=(1-k_n)u_n+k_nu_{n-1}+f(u_n)$, one learned scalar $k_n$ per block. With $\eta=1$ our block *is* this update with
$k_n\equiv\beta$, and LM-ResNet's learned $k_n$ also go to about $-1$ in late layers, as our CIFAR-100 coefficients do. Its
CIFAR gains (0.3–0.7 pp at 20–56 layers) come from single runs against post-activation baselines copied from He et al.,
while the pre-activation change alone is worth about 0.24 pp. Momentum ResNets [19] keep a velocity
$v_{n+1}=\gamma v_n+(1-\gamma)f(x_n)$. They are designed for invertibility (activation memory), and with 10 seeds they show no
accuracy gain over ResNet (CIFAR-100: 76.39 ± 0.18 vs 76.86 ± 0.25). Layer-aggregation modules (RLA, MRLA, DLA, DIANet, DSNet)
and recent Transformer cross-depth mixers (DenseFormer, Hyper-Connections, DCA, MUDDFormer) do report gains, but with richer
mixers: per-channel or input-dependent weights, or a widened residual stream. Their own ablations show that the scalar,
single-stream version, which is our design, gives no gain (DSNet's unweighted dense sum; Hyper-Connections with $n=1$;
MRLA with $\lambda_o$ fixed). The full review is in `reports/Depth memory literature review.md`. None of these works uses
history to *reduce* computation. Momentum ResNets save activation memory, not FLOPs.

**Reliance is not benefit.** Morcos et al. [33] ablate single units and find that a network's reliance on individual directions
tracks its generalization, not how informative the units look. ROAR [1], "Rethinking the value of network pruning" [2] and Fixup [20] all show that a trained
model's dependence on a component says nothing about whether a model trained without it is worse. This is why every test
below compares against a *retrained* or *matched-compute* control, never only against the lesioned original.

---

## 3. Methods: theory

Notation. Stage $s$ has blocks $l=l_s,\dots,l_s+n-1$; the first block of a stage (the *entry*) changes resolution or width,
uses the standard projected shortcut, and is never memory-equipped or skipped. All other blocks are *eligible*. ResNet-32
has $n=5$ blocks per stage, 15 blocks, 12 eligible; ResNet-20 has $n=3$, 9 blocks, 6 eligible. Width 16/32/64.
$F_l(x)=\mathrm{BN}(\mathrm{conv}(\mathrm{ReLU}(\mathrm{BN}(\mathrm{conv}(x)))))$ is the residual branch, $\|\cdot\|$ the
per-image Euclidean norm over all channels and positions, $\Delta_l=x_l-x_{l-1}$.

### 3.0 What the input is, and the architecture

**Input $X$.** CIFAR-10/100 [37] give 32×32 RGB images with $K=10$/100 classes. The 50,000 training images are split once,
class-stratified (split seed 20260929, identical for every run), into 45,000 for training and 5,000 for validation; the 10,000 test
images are used once per trained model. A mini-batch is a tensor $X\in\mathbb R^{B\times3\times32\times32}$ ($B=128$ in training)
with labels $y\in\{1,\dots,K\}^B$; one entry $X_{b,c,i,j}$ is the normalized intensity of colour channel $c$ at pixel $(i,j)$ of
image $b$. From raw intensities $u\in\{0,\dots,255\}^{3\times32\times32}$,

$$
\tilde u=\mathrm{flip}_f\big(\mathrm{crop}_{r,s}(\mathrm{pad}_4(u))\big),\quad (r,s)\sim U\{0,\dots,8\}^2,\ f\sim\mathrm{Bern}(\tfrac12),\qquad
X_{b,c,i,j}=\frac{\tilde u_{c,i,j}/255-\mu_c}{\sigma_c}, \tag{16}
$$

with $\mu=(0.4914,0.4822,0.4465)$, $\sigma=(0.2470,0.2435,0.2616)$ for CIFAR-10 and $\mu=(0.5071,0.4867,0.4408)$,
$\sigma=(0.2675,0.2565,0.2761)$ for CIFAR-100 (validation/test images are only normalized). The crop/flip random numbers come from a
generator seeded by (seed, epoch, image index) and the epoch order from (seed, epoch), so all methods with the same seed see the same
augmented images in the same order. Inside the network every block input $x_l$, output, memory $M_l$, shortcut $S_l$ and gate
average $E_l$ lies in $\mathbb R^{B\times C_s\times H_s\times W_s}$, $(C_s,H_s)=(16,32),(32,16),(64,8)$; block inputs are
ReLU outputs, hence non-negative.

**Everything is per image except BatchNorm in training.** Convolutions, ReLU, the memory write/read, the gate scores and the skip
decisions act on each image separately; the memory is a state along the depth of *one* image and never mixes images. The only
cross-image operation is batch normalization [36] in training mode. Per channel $c$, with means over $n=BHW$ values,

$$
\hat z_{bcij}=\frac{z_{bcij}-\mu_c}{\sqrt{v_c+\epsilon}},\quad y=\gamma_c\hat z+\psi_c,\qquad
\frac{\partial L}{\partial z_{bcij}}=\frac{\gamma_c}{\sqrt{v_c+\epsilon}}\Big(\bar g_{bcij}-\langle\bar g\rangle_c-\hat z_{bcij}\langle\bar g\hat z\rangle_c\Big), \tag{17}
$$

with $\bar g=\partial L/\partial y$, $\langle\cdot\rangle_c$ the mean over $(b,i,j)$, $\partial L/\partial\gamma_c=\sum\bar g\hat z$,
$\partial L/\partial\psi_c=\sum\bar g$. The two subtracted means are the only path by which one image's gradient depends on the
others, and the reason training batch size changes accuracy for every method. In evaluation BN uses running statistics
(momentum 0.1) and is a fixed per-channel affine map, so every image is processed independently.

**Architecture.** Post-activation CIFAR ResNets [34] of width 16, depth $6n+2$. Stem: 3×3 conv 3→16, BN, ReLU. Branch
$F_l(x)=\mathrm{BN}_2(W_2*\sigma(\mathrm{BN}_1(W_1*x)))$ with two 3×3 convs (no bias). Stage entries of stages 2 and 3 use stride 2
in $W_1$, double the width, and have the projection shortcut $P(x)=\mathrm{BN}(W_P*x)$, $W_P$ 1×1 stride 2; the stage-1 entry has
the identity. Every history (memory, gate EMA, LM-ResNet's previous input) is reset at the entry to $P(x_e)$; Momentum's velocity to 0.
Head: global average pooling, linear 64→$K$.

| Layer | Output | Params | MACs |
|---|---|---|---|
| Stem conv3×3 3→16 + BN | 16×32×32 | 464 | 0.44 M |
| Stage-1 block (×n): 2× conv3×3 16→16 + 2 BN | 16×32×32 | 4,672 | 4.72 M |
| Stage-2 entry: conv3×3 s2 16→32, conv3×3 32→32, 2 BN; $P$: conv1×1 s2 + BN | 32×16×16 | 14,528 | 3.67 M |
| Stage-2 eligible block (×(n−1)) | 32×16×16 | 18,560 | 4.72 M |
| Stage-3 entry (32→64) | 64×8×8 | 57,728 | 3.67 M |
| Stage-3 eligible block (×(n−1)) | 64×8×8 | 73,984 | 4.72 M |
| GAP + linear 64→K | K | 6,500 (K=100) | 0.006 M |
| **ResNet-32** (n=5), K=100 | | **472,756** | **69.13 M** |
| **ResNet-20** (n=3), K=100 | | **278,324** | **40.82 M** |

| Model | Depth | Params (K=100) | MACs | Added |
|---|---|---|---|---|
| ResNet / Mem-fixed / any + SD | 32 | 472,756 | 69.13 M | — (memory: buffers; SD: training rule) |
| Mem-learned | 32 | 472,780 | 69.13 M | 2 scalars × 12 blocks |
| ConvNet-AIG | 32 | 480,908 | 69.14 M | gate per eligible block: $16C+82$ params, $16C+32$ MACs |
| ResNet / Mem-fixed / Momentum | 20 | 278,324 | 40.82 M | — ($\gamma$ fixed) |
| Mem-learned | 20 | 278,336 | 40.82 M | 2 scalars × 6 blocks |
| LM-ResNet | 20 | 278,330 | 40.82 M | 1 scalar ($k$) × 6 blocks |

(Counted with forward hooks on the built models, CPU; conv + linear only. CIFAR-10: −5,850 parameters. Every eligible block costs
$2\cdot9C^2HW=4.72$ M MACs at all three resolutions; 12 eligible blocks are 82 % of ResNet-32's MACs.)

**Initialization.** Conv weights Kaiming-normal with fan-out [35], linear $N(0,0.01^2)$ with zero bias, BN $\gamma=1,\psi=0$; every
tensor from its own generator seeded by (seed, module name), so for a given seed all methods start from identical backbone weights.
Learned memory: $\eta=0.5$, $\beta=0.1$; LM-ResNet $k\sim U[-0.1,0]$; ConvNet-AIG gates $N(0,0.1^2)$ with second-layer bias $(0,+2)$
(gate open with probability $\sigma(2)\approx0.88$ at the start).

### 3.1 The depth-memory block

Each eligible block writes its input into a memory and reads a mixture of the current input and the *previous* memory
(the corrected "previous" read of phase 4):

$$
M_l=(1-\eta_l)\,M_{l-1}+\eta_l\,x_l,\qquad
S_l=(1-\beta_l)\,x_l+\beta_l\,M_{l-1},\qquad
x_{l+1}=\mathrm{ReLU}\big(F_l(x_l)+S_l\big). \tag{1}
$$

$M$ is reset at each stage entry to the projected entry input $P(x_{l_s})$. Learned version: $\eta_l=\sigma(a_l)$,
$\beta_l=\tanh(b_l)$, one scalar each per block, initialised at $\eta=0.5$, $\beta=0.1$. Fixed version: $\eta=\beta=0.5$.

**Unrolled form.** Solving the write recursion inside one stage gives an EMA over all earlier inputs of the stage,

$$
M_{l-1}=(1-\eta)^{\,l-l_s}\,P(x_{l_s})+\sum_{j=l_s+1}^{l-1}\eta(1-\eta)^{\,l-1-j}\,x_j \tag{2}
$$

(written for constant $\eta$). The weights sum to one, so $M$ is a convex combination of the stage's history. The read is

$$
S_l=x_l+\beta_l\,\big(M_{l-1}-x_l\big). \tag{3}
$$

The shortcut is the identity plus $\beta$ times the *innovation* $M_{l-1}-x_l$ (minus sign included). For $\beta>0$ it pulls
$x_l$ toward its history (a low-pass filter along depth). For $\beta<0$ it pushes away from the history and amplifies the newest
change (a high-pass filter along depth). With $z$ the depth-shift operator, the EMA has transfer function
$H(z)=\eta/(1-(1-\eta)z^{-1})$, and the read is $1+\beta z^{-1}(H(z)-z)$. At $\beta=-1$ the gain at the highest depth frequency
($z=-1$) exceeds one. This is the "amplifying" shortcut the CIFAR-100 stage-3 blocks learn ($\beta\to-1$, $S\approx 2x-M$).

**Special cases.** $\beta=0$ gives ResNet. $\eta=1$ gives $M_{l-1}=x_{l-1}$, and (1) becomes

$$
x_{l+1}=\mathrm{ReLU}\big(F_l(x_l)+(1-\beta_l)x_l+\beta_lx_{l-1}\big), \tag{4}
$$

the LM-ResNet block [7] with $k_l\equiv\beta_l$, apart from the post-activation ReLU. Our `two_skip` arm is $k=0.5$.

**Cost.** Per eligible block the memory adds two scalar parameters and about 3 multiply-adds per activation element:
$3CHW$ against $2\cdot 9C^2HW$ for the two 3×3 convolutions, a fraction $1/(6C)$, i.e. 1.0 % at $C=16$ and 0.26 % at $C=64$.
In MACs the memory is free. In *latency* it is not: at batch 1 the GPU is launch-bound, and the 3–4 extra unfused element-wise
kernels per block are what we measured as a 1.7–1.9× slowdown. Any compute claim must therefore be checked in both MACs and
wall-clock time.

### 3.2 Linear-multistep view and stability

Ignore the ReLU and read (4) as a discretisation of $\dot u=f(u)$ with step $h$. The general two-step scheme is
$u_{n+1}=(1-k)u_n+ku_{n-1}+h\,c\,f(u_n)$. Taylor-expanding $u_{n\pm1}$ around $t_n$:

$$
\begin{aligned}
u_{n+1}-\big[(1-k)u_n+ku_{n-1}+hc\,\dot u_n\big]
&=h(1+k-c)\,\dot u_n+\tfrac{h^2}{2}(1-k)\,\ddot u_n\\
&\quad+\tfrac{h^3}{6}(1+k)\,\dddot u_n+O(h^4).
\end{aligned} \tag{5}
$$

Consistency (order 1) requires $c=1+k$. The learned branch $F$ can absorb that constant, so every $k$ is consistent.
Order 2 additionally requires $k=1$, i.e. $u_{n+1}=u_{n-1}+2hf(u_n)$ (leapfrog). **Zero-stability** is set by the
characteristic polynomial

$$
\rho(z)=z^2-(1-k)z-k=(z-1)(z+k). \tag{6}
$$

The roots are $1$ and $-k$. The scheme is zero-stable iff $|k|\le1$, with a simple root on the unit circle. Hence:

* $-1<k<1$: stable, first order. The parasitic mode $(-k)^n$ decays, so history only damps or speeds up the transient.
* $k=-1$: $\rho(z)=(z-1)^2$, a **double root at 1**. The scheme is *not* zero-stable, and a perturbation grows *linearly*
  in the number of consecutive such blocks. This is the extrapolating shortcut $u_{n+1}=2u_n-u_{n-1}+\dots$ that our CIFAR-100
  blocks approach. It predicts, and agrees with, our phase-3 observation that fixing $\beta=-1$ in several consecutive
  blocks without a ramp makes activations grow and training fail.
* $k=1$: stable and second order, but only weakly (the root $-1$ never decays).

For $\eta<1$ the read uses the whole EMA (2). The scheme becomes a fractional, long-memory update. Its characteristic
function has the extra root $1-\eta$, which lies inside the unit circle for $0<\eta<1$, so the stability limits on $\beta$ stay the
same. In short: **history can change the order and the transient of the depth update, and the stability bound limits how far.**
Sec. 3.5 uses this.

### 3.3 Test A — depth history as a training-free skip signal

**Gate.** At an eligible block, *before* $F_l$ runs, compute one of two scores per image:

$$
g^{\text{prev}}_l=\frac{\|x_l-x_{l-1}\|}{\|x_l\|},\qquad
g^{\text{ema}}_l=\frac{\|x_l-E_{l-1}\|}{\|x_l\|},\quad
E_l=\tfrac12E_{l-1}+\tfrac12x_l, \tag{7}
$$

with $E$ a *shadow* EMA (η = 0.5), reset like $M$ at stage entry. The shadow EMA can be computed in any network, so ResNet
checkpoints get the same gate. Skip block $l$ for this image if $g_l<\tau_l(p)$. A skipped block outputs
$\mathrm{ReLU}(S_l)$ ($=\mathrm{ReLU}(x_l)=x_l$ for ResNet), and the memory is still written.

**Why it should work (iterative refinement).** Skipping block $l$ injects the error $e_l=F_l(x_l)$ into the stream (exactly
$x_{l+1}-\mathrm{ReLU}(S_l)$, bounded by $\|F_l(x_l)\|$ because ReLU is 1-Lipschitz). The *oracle* score
$o_l=\|F_l(x_l)\|/\|x_l\|$ measures that error but needs the branch, so it saves nothing. The gate is useful if $g_l$ predicts
$o_l$. Write the step as the composition of two estimates:

$$
\begin{aligned}
\|F_l(x_l)\|&\le\|F_{l-1}(x_{l-1})\|+\underbrace{\|F_l(x_l)-F_{l-1}(x_l)\|}_{\delta_l\ \text{(weight drift)}}\\
&\quad+L_{l-1}\,\|x_l-x_{l-1}\|,
\end{aligned} \tag{8}
$$

with $L_{l-1}$ the Lipschitz constant of $F_{l-1}$. Before the ReLU, $\|F_{l-1}(x_{l-1})\|$ equals $\|\Delta_l\|$. Under two
assumptions, **(R1) smooth weights across depth** ($\delta_l$ small, i.e. $F_l\approx F_{l-1}$) and **(R2) contraction in late
blocks** (the refinement converges, so $\|\Delta_l\|$ decreases), (8) gives $o_l\lesssim(1+L)\,g^{\text{prev}}_l+\delta_l/\|x_l\|$.
A small history change then bounds the error of skipping. The EMA score replaces $\Delta_l$ by
$x_l-E_{l-1}=\sum_{j\ge0}2^{-(j+1)}\big(x_l-x_{l-1-j}\big)=\sum_{i\ge0}2^{-i}\,\Delta_{l-i}$ (the reset term closes the
sum at the stage entry): a geometrically weighted sum of recent increments.
This is more robust when the trajectory oscillates between blocks, as the alternating-sign coefficients of the learned memory
suggest it does.

**From stream error to the label.** Let $\Phi_{l+1\to L}$ be the rest of the network, Lipschitz with constant
$\Lambda_l\le\prod_{j>l}(1+L_j)$. Global pooling and the linear head $W$ change the logits by at most
$\|W\|\,\Lambda_l\,\|e_l\|$. The prediction cannot flip while

$$
\|F_l(x_l)\|<\frac{m(x)}{\sqrt2\,\|W\|\,\Lambda_l}, \tag{9}
$$

where $m(x)$ is the logit margin. Two consequences for the design. (a) A single global threshold is wrong, because $\Lambda_l$
shrinks toward the output. Hence the *per-block* quantile threshold $\tau_l(p)$. (b) Images with a large margin tolerate more
skipping, so an image-adaptive gate can beat a fixed pattern *at equal average compute* only if $g_l$ correlates with
$\|F_l\|/m(x)$ across images, not only across blocks.

**Where it should fail.** (R1) is exactly what Cohen et al. [10] find often false for trained ResNets. (R2) fails in early
blocks, where features are still being built. The ReLU makes $\|\Delta_l\|\le\|F_{l-1}(x_{l-1})\|$ (for $x_{l-1}\ge0$, clipping
can only shrink the change), so a small $\Delta$ can hide a large but clipped update. Finally, the checkpoints were trained with
all blocks on. Skipping is a train–test mismatch, so large absolute drops are expected (→ Test B).

**Calibration.** $\tau_l(p)$ is the $p$-quantile of $g_l$ on a calibration half of validation (2,500 images), computed
*sequentially*: block $l$'s threshold is set given that blocks $<l$ are already gated. Without this, calibrating on the full
forward cascades. Once early blocks are skipped, later scores shrink, and a nominal 25 % gate removed about 46 % of branch MACs.
With sequential calibration the realised rate at each block equals $p$ on the calibration set, so the expected branch MACs
saved are $p\cdot\sum_lc_l/\sum_lc_l$, with $c_l$ the branch MACs of block $l$.

**Why the matched random control.** Accuracy under skipping depends mostly on *how much* is skipped and *where*. For each
checkpoint and condition, the `random` control skips block $l$ per image with probability equal to the gate's realised rate
$\hat p_l$ on the evaluation images (3 realisations). Expected MACs are then equal per block, so

$$
\mathrm{Acc}(\text{gate})-\mathrm{Acc}(\text{random}\mid\hat p) \tag{10}
$$

isolates *which images* the gate picks. That is the information the history carries. This is the primary contrast.
`late` and `distributed` (static 25/50 %) and the prior ranked baselines `simrank` (skip blocks with the highest mean cosine
$\cos(x_l,x_{l+1})$ first, as in ShortGPT) and `lesionrank` (smallest single-block calibration drop first, as in Veit et al.)
place the skipped *blocks* well but use the same blocks for every image.

**Secondary: is history a better signal in memory networks?** In a memory network, $S_l$ already contains the history, so
skipping leaves $\mathrm{ReLU}(S_l)$ rather than $x_l$. If the network has learned to put part of the update into $S$, the error
(8) is smaller. The contrast is $\mathrm{drop}(\text{memory})-\mathrm{drop}(\text{ResNet})$ at matched condition.

### 3.4 Test B — memory as a substitute for a dropped block

**Stochastic depth.** During training, eligible block $k$ of $N$ keeps its branch for each sample with probability
$s_k=1-\tfrac kN(1-p_L)$, $p_L=0.5$, and scales a kept branch by $1/s_k$:

$$
x_{l+1}=\mathrm{ReLU}\Big(\frac{b_l}{s_l}F_l(x_l)+S_l\Big),\qquad b_l\sim\mathrm{Bernoulli}(s_l). \tag{11}
$$

Because $\mathbb E[b_l/s_l]=1$, the expected pre-activation equals the deterministic network's, so evaluation runs unscaled.
For ResNet-32 the expected number of active eligible blocks is

$$
\sum_{k=1}^{N}s_k=N-(1-p_L)\frac{N+1}{2}=12-0.5\cdot6.5=8.75, \tag{12}
$$

a mean survival of 0.73. Training thus covers sub-networks with about 27 % of eligible branches removed, and skipping at test
time stays in distribution. ConvNet-AIG is trained with target rate 0.7 so that its compute is comparable.

**Why memory could make a skip cheaper (extrapolation argument).** Suppose block $l$ is dropped. ResNet passes $x_l$ and loses
$F_l(x_l)$ entirely. A memory block with $\eta=1$ passes $S_l=(1-\beta)x_l+\beta x_{l-1}=x_l-\beta\Delta_l$. Under (R1–R2),
$F_l(x_l)\approx F_{l-1}(x_{l-1})\approx\Delta_l$ (pre-activation). The error left by the skip is then

$$
\big\|F_l(x_l)-(-\beta\Delta_l)\big\|\approx|1+\beta|\,\|\Delta_l\|+O(\delta_l+L\|\Delta_l\|^2), \tag{13}
$$

which is minimised at $\beta=-1$. **A shortcut with $\beta=-1$ is a first-order extrapolation of the missing update.** For
$\eta<1$ the extrapolation uses the smoothed slope $x_l-M_{l-1}$ (Sec. 3.3) instead of $\Delta_l$. Stochastic depth gives the
optimiser a direct incentive to move $\beta$ toward this value in blocks that are often dropped. So the theory makes a testable
prediction beyond accuracy: **under stochastic depth, late blocks (lowest $s_k$) should learn more negative $\beta$ than in core
training**, and memory+SD should lose less than ResNet+SD when blocks are skipped.

**Where it should fail.** (i) The same (R1) caveat: if adjacent blocks compute unrelated updates, $\Delta_l$ does not predict
$F_l(x_l)$. (ii) Stability, from (6): $\beta=-1$ is the double-root case. When $m$ *consecutive* blocks are dropped, each
extrapolates the previous extrapolation, and the error grows like $m\,\|\Delta\|$ instead of staying bounded. Late blocks, where
SD drops most, are exactly where consecutive drops are likely. (iii) The ReLU clips negative extrapolations. (iv) Memory does
not change MACs, but it costs latency (Sec. 3.1), so a smaller accuracy drop must be weighed against wall-clock time.

**Learned gate baseline (ConvNet-AIG).** Gate $g_l=\arg\max\,\mathrm{MLP}(\mathrm{avgpool}(x_l))\in\{0,1\}$. In training the
gate uses a hard Gumbel-softmax sample with a straight-through gradient,
$\hat g=\mathrm{onehot}(\arg\max(\ell+G))$ in the forward pass and $\nabla\,\mathrm{softmax}((\ell+G)/\tau)$ in the backward pass,
with $G$ i.i.d. Gumbel and $\tau=1$. The loss is
$\mathcal L=\mathrm{CE}+\lambda\,\frac1N\sum_l(\bar g_l-t)^2$ with $\bar g_l$ the batch mean of $g_l$, $t=0.7$, $\lambda=2$.
AIG is the learned, image-adaptive upper reference for "skip per image". If the history gate of Test A on SD checkpoints comes
close to AIG at equal realised rate *without training a gate*, that is the result worth having.

### 3.5 Test C — memory as a substitute for depth

**Argument from the order of the scheme.** If a stage integrates $\dot u=f(u)$ over a fixed "time" $T$ with $N$ blocks
($h=T/N$), a scheme of order $q$ has global error $\varepsilon\approx C\,T\,h^{q}$. To reach error $\varepsilon$ it needs

$$
N_q\approx T\Big(\frac{CT}{\varepsilon}\Big)^{1/q}\quad\Rightarrow\quad
\frac{N_2}{N_1}\approx\Big(\frac{\varepsilon}{CT}\Big)^{1/2}\ll1 . \tag{14}
$$

A second-order history block could thus replace several first-order blocks. This is the logic behind LM-ResNet's
compression claim [7]. By (5)–(6) the gain requires $k\to1$ (leapfrog, weakly stable). In practice learned $k$ settles in
$(-1,0)$, where the scheme is only first order with a different error constant, $\tfrac12(1-k)$ in (5). The *best* the theory then
promises is a constant-factor gain: $(1-k)/2$ ranges over $(0,1)$, which at fixed order is equivalent to at most a $1/(1-k)$-fold
larger step.

**Momentum ResNet.** $v_l=\gamma v_{l-1}+(1-\gamma)F_l(x_l)$, $x_{l+1}=x_l+v_l$ is a discretisation of the heavy-ball ODE
$\epsilon\ddot x+\dot x=f(x)$, $\epsilon=\gamma/(1-\gamma)$. Without the ReLU the update is exactly invertible:
$x_l=x_{l+1}-v_l$, $v_{l-1}=(v_l-(1-\gamma)F_l(x_l))/\gamma$. That is the activation-memory saving Sander et al. report. (Our
post-activation version, $x_{l+1}=\mathrm{ReLU}(x_l+v_l)$, keeps the recursion but not exact invertibility.) Momentum adds
inertia, not order: it is a first-order scheme for the first-order ODE. Theory gives no reason to expect fewer blocks for equal
accuracy, which agrees with their 10-seed null result.

**Where the depth argument fails.** (i) Trained ResNets are not discretisations of one smooth vector field (Cohen et al. [10]),
so $T$, $h$ and $C$ in (14) are not fixed quantities. (ii) Accuracy depends on the separability of the final features, not on
trajectory error. (iii) BN and post-activation ReLU break the linear analysis. (iv) Removing blocks also removes *parameters*
(ResNet-20 has about 0.27 M against 0.46 M for ResNet-32). History adds two scalars per block and cannot replace capacity.

**Contrasts.** Primary: ResNet-20+memory − ResNet-20 (does history help at low depth, where (14) predicts the largest effect?)
and ResNet-20+memory − ResNet-32, judged by TOST with margin ±0.5 pp (does history replace 12 blocks?). LM-ResNet ($k$ free,
init $U[-0.1,0]$, no weight decay) and Momentum ResNet ($\gamma=0.9$) are the prior-work arms at the same depth.

### 3.6 Statistics and what three seeds can resolve

All contrasts are paired by seed (same split, same backbone initialisation). For paired differences $d_1..d_n$:
$\bar d$, $s_d$, $\mathrm{se}=s_d/\sqrt n$, a two-sided $t$ interval, and for equivalence the TOST $p$-value

$$
p_{\text{TOST}}=\max\Big(F_{t,n-1}\big(\tfrac{\bar d-\delta}{\mathrm{se}}\big),\;1-F_{t,n-1}\big(\tfrac{\bar d+\delta}{\mathrm{se}}\big)\Big),\quad\delta=0.5\text{ pp}. \tag{15}
$$

Holm's step-down procedure [40] controls the family-wise error over the $m=36$ primary contrasts of Test A:
$\tilde p_{(i)}=\max_{j\le i}\min\{1,(m-j+1)p_{(j)}\}$ for the ordered p-values; TOST follows [39]. **Resolution at
$n=3$:** in phases 1–4 the SD of paired accuracy differences was about 0.3–0.5 pp, so $\mathrm{se}\approx0.17$–$0.29$ pp. With
$t_{0.975,2}=4.30$ the smallest effect detectable at $\alpha=0.05$ is about $4.3\,\mathrm{se}\approx0.75$–$1.25$ pp. The 90 % TOST
interval has half-width $t_{0.95,2}\,\mathrm{se}=2.92\,\mathrm{se}\approx0.5$–$0.85$ pp, so **equivalence at ±0.5 pp is out of
reach at $n=3$**. Pilot differences below about 1 pp are reported as *unresolved*, never as "equivalent". Test A uses all
five seeds and is less affected. Its gate-minus-random differences are expected to be several pp.

### 3.7 Forward and backward computation of every model

Notation: $a_l$ pre-activation, $x_{l+1}=\sigma(a_l)$, $g_l=\partial L/\partial x_l$, $\delta_l=\mathbf 1[a_l>0]\odot g_{l+1}$, and
$J_l^\top\delta$ the vector–Jacobian product of the branch $F_l$ (back through $\mathrm{BN}_2$ with (17), $W_2^\top$, the ReLU mask,
$\mathrm{BN}_1$, $W_1^\top$; the same pass accumulates the branch's weight gradients). The loss is the mean cross-entropy of the logits
$\zeta_b=W_{fc}\,\mathrm{GAP}(x_{L,b})+c$; the backward pass starts from

$$
\frac{\partial L}{\partial\zeta_b}=\frac1B\big(\mathrm{softmax}(\zeta_b)-e_{y_b}\big),\qquad
g_{L,bcij}=\frac1{HW}\Big(W_{fc}^\top\frac{\partial L}{\partial\zeta_b}\Big)_c. \tag{18}
$$

**Plain and ResNet.** Plain: $x_{l+1}=\sigma(F_l(x_l))$, $g_l=J_l^\top\delta_l$. ResNet: $x_{l+1}=\sigma(F_l(x_l)+x_l)$,
$g_l=J_l^\top\delta_l+\delta_l$; at an entry block $g_l=J_l^\top\delta_l+J_P^\top\delta_l$.

**Depth memory (read $M_{l-1}$, Eq. 1).** $M_l$ is used by block $l+1$ in its write and in its read, so with
$\mu_l=\partial L/\partial M_l$:

$$
\mu_l=(1-\eta_{l+1})\,\mu_{l+1}+\beta_{l+1}\,\delta_{l+1},\quad \mu_{\rm last}=0,\qquad
g_l=J_l^\top\delta_l+(1-\beta_l)\,\delta_l+\eta_l\,\mu_l, \tag{19}
$$

$$
\frac{\partial L}{\partial\beta_l}=\langle\delta_l,\,M_{l-1}-x_l\rangle,\quad
\frac{\partial L}{\partial\eta_l}=\langle\mu_l,\,x_l-M_{l-1}\rangle,\quad
\frac{\partial L}{\partial b_l}=(1-\beta_l^2)\frac{\partial L}{\partial\beta_l},\quad
\frac{\partial L}{\partial a_l}=\eta_l(1-\eta_l)\frac{\partial L}{\partial\eta_l}, \tag{20}
$$

($\langle\cdot,\cdot\rangle$ sums over batch, channels and positions; $a_l,b_l$ the raw parameters). At the entry, $S_e=P(x_e)$ seeds
$M$, so $\partial L/\partial S_e=\delta_e+\mu_e$. Consequences: (i) the memory of the last block of a stage is never read, so
$\partial L/\partial\eta_{\rm last}=0$ exactly and its $\eta$ stays 0.50 (seen in every learned run, blocks 4, 9, 14 in Table B2);
(ii) $\mu$ is driven only through $\beta_{l+1}\delta_{l+1}$, so at $\beta\equiv0$ no $\eta$ gets a gradient (hence $\beta_0=0.1$);
(iii) unrolled, block $k$ receives a direct gradient $\eta_k\sum_{l>k}\beta_l\prod_{j=k+1}^{l-1}(1-\eta_j)\,\delta_l$ from every later
block of its stage, a set of extra short paths; (iv) $\beta_l$ follows the correlation of $\delta_l$ with the innovation
$M_{l-1}-x_l$ (Sec. 3.4).

**Stochastic depth (± memory).** Training: $x_{l+1}=\sigma\big(\tfrac{b_l}{s_l}F_l(x_l)+S_l\big)$, $b_l\sim\mathrm{Bern}(s_l)$ per
image (Eq. 11); the memory is written either way. Backward: $g_l=\tfrac{b_l}{s_l}J_l^\top\delta_l+[\delta_l$ (ResNet) or
$(1-\beta_l)\delta_l+\eta_l\mu_l$ (memory)$]$ with $\mu$ from (19). The branch is computed for the whole batch and masked after
$\mathrm{BN}_2$, so a dropped image still enters that BN's batch statistics and receives a small gradient through the cross-image
terms of (17).

**ConvNet-AIG.** Gate logits $\ell_l=W_b\,\sigma(\mathrm{BN}(W_a\,\mathrm{GAP}(x_l)))+c$ ($C\to16\to2$). Training:
$y=\mathrm{softmax}((\ell_l+G)/\tau)$, $G_k=-\log(-\log U_k)$, $q_l=\mathbf 1[\arg\max y=1]-\mathrm{sg}(y_1)+y_1$ (hard forward,
soft backward), $x_{l+1}=\sigma(q_lF_l(x_l)+x_l)$, $\mathcal L=\mathrm{CE}+\tfrac{\lambda}{N}\sum_l(\bar q_l-t)^2$; evaluation
$q=\mathbf 1[\ell_{l,1}>\ell_{l,0}]$. Backward:

$$
\frac{\partial\mathcal L}{\partial q_{l,b}}=\langle\delta_{l,b},F_l(x_l)_b\rangle+\frac{2\lambda}{NB}(\bar q_l-t),\qquad
\frac{\partial\mathcal L}{\partial\ell_{l,b}}=\frac{\partial\mathcal L}{\partial q_{l,b}}\,\frac1\tau\,y_{b,1}\,(e_1-y_b), \tag{21}
$$

then back through the gate MLP and GAP into $x_l$ (and through the gate's BN, which couples images like (17)).

**LM-ResNet.** $x_{l+1}=\sigma(F_l(x_l)+(1-k_l)x_l+k_lx_{l-1})$ ($x_{l-1}=P(x_e)$ after an entry). Backward:

$$
g_l=J_l^\top\delta_l+(1-k_l)\,\delta_l+k_{l+1}\,\delta_{l+1},\qquad \frac{\partial L}{\partial k_l}=\langle\delta_l,\,x_{l-1}-x_l\rangle, \tag{22}
$$

i.e. (19)–(20) at $\eta=1$ ($\mu_l=k_{l+1}\delta_{l+1}$) with unbounded $\beta\equiv k$.

**Momentum ResNet.** $v_l=\gamma v_{l-1}+(1-\gamma)F_l(x_l)$, $x_{l+1}=\sigma(x_l+v_l)$, $v=0$ at stage start. With
$\nu_l=\partial L/\partial v_l$:

$$
\nu_l=\delta_l+\gamma\,\nu_{l+1},\quad \nu_{\rm last+1}=0,\qquad g_l=\delta_l+(1-\gamma)\,J_l^\top\nu_l, \tag{23}
$$

so each branch receives the discounted sum $\sum_j\gamma^j\delta_{l+j}$ of all later gradients of its stage, times $1-\gamma=0.1$.

**Training-free gate (Test A).** No parameters, no backward pass; evaluation mode only. Scores (7), thresholds set sequentially on
the calibration set $C$:

$$
\tau_l(p)=Q_p\{s_l(i): i\in C,\ \text{blocks}<l\ \text{gated with}\ \tau_{<l}(p)\},\qquad
\text{MAC fraction}=1-\frac{\sum_l\hat q_l\,c_l}{\mathrm{MAC}_{\rm full}},\quad c_l=2\cdot9C^2HW, \tag{24}
$$

with $\hat q_l$ the realized skip rate. Controls: random = Bernoulli($\hat q_l$) per image and block (3 seeded realizations); late /
distributed = the last $k$ / the eligible blocks number $\lceil jN/k\rceil$, $k=\lfloor Np+0.5\rfloor$; sim-rank = largest calibration
mean $\cos(x_l,x_{l+1})$ first; lesion-rank = smallest single-block calibration drop first. For accuracy the branch is computed and
zeroed per skipped image, which equals real skipping because evaluation-mode BN is per image.

**Numerical check.** The gradients (17), (19)–(23) and the stochastic-depth mask were implemented by hand
(`compute_v1/report_v1/check_backward.py`, five-block stage with random 3×3 conv branches, float64, CPU) and compared with autograd:
maximum relative errors 1.4e-16 to 4.9e-16 for all of $\partial L/\partial x$, $\partial L/\partial M_{\rm seed}$,
$\partial L/\partial\eta$, $\partial L/\partial\beta$ (memory + SD), $\partial L/\partial x$, $\partial L/\partial k$ (LM),
$\partial L/\partial x$ (Momentum), the AIG logit gradient and the train-mode BN input gradient; $\partial L/\partial\eta_{\rm last}=0$
exactly.

**Implementation compared with the design** (no bugs, but each changes what a result means): (a) stochastic depth is per image
(drop-path), not per mini-batch as in [17], and dropped images stay in the branch's BN statistics; (b) ConvNet-AIG computes and masks
every branch, so its savings are counted MACs, like Test A's, and its gate weights are in the weight-decay group; (c) LM-ResNet and
Momentum ResNet keep our post-activation ReLU, so Momentum ResNet is not exactly invertible, and their histories restart at every
entry; (d) the Test-A gate's EMA uses $\eta=0.5$ in every model, so in Mem-learned networks it is not the network's own memory;
(e) MACs count convolutions and the linear layer only.

---

## 4. Experimental protocol

**Common recipe** (unchanged from phases 1–4; `depth_memory_experiment.py` imported unchanged). CIFAR-10/100, stratified
45k/5k train/validation split, pad-4 random crop and horizontal flip, SGD (momentum 0.9) with learning rate 0.1 and a cosine
schedule over 100 epochs, weight decay 5e-4 (none on the memory scalars), batch 128, fp32. The checkpoint with the best
validation accuracy is selected and tested at that epoch. All memory runs use the corrected *previous* read. Precisely:

$$
u_{t+1}=0.9\,u_t+\nabla_\theta L_t+\lambda\theta_t,\quad \theta_{t+1}=\theta_t-\alpha_e u_{t+1},\quad
\alpha_e=0.05\big(1+\cos(\pi e/100)\big),\ e=0,\dots,99, \tag{25}
$$

(PyTorch SGD, no dampening or Nesterov; $\lambda=5\cdot10^{-4}$ on convolutions, BN, linear layer and AIG gates, 0 on the memory
scalars and LM's $k$; learning rate stepped per epoch [38], no warm-up). $\lceil45{,}000/128\rceil=352$ steps per epoch, 35,200 in
total, FP32 on one shared RTX 2060. Validation after every epoch (batch 128, BN in evaluation mode); the best-validation checkpoint is
tested once. Interrupted runs resume from their last checkpoint with identical data order and random state. Outputs per run:
`config.json`, `history.csv` (per-epoch train/validation loss and accuracy), `epochs/NNNN/coefficients.csv`, `best.pt`, and
`result.json` (selected epoch, validation and test accuracy/loss, intervention effects).

| Test | Models | Data / seeds (pilot) | Runs | Primary contrast |
|---|---|---|---|---|
| A gate | ResNet-32: resnet, mem-fixed, mem-learned (`results_prev`, b128) | C-10/100 × 5 seeds | 30 ckpts, no training | gate − matched random; 2 gates × 3 $p$ × 2 data × 3 methods = 36, Holm |
| B train-to-skip | SD × {resnet, mem-fixed, mem-learned}; ConvNet-AIG | C-100 × {0,4,42} | 9 + 3 | drop(mem+SD) − drop(ResNet+SD) at 25/50 % skip |
| C depth | ResNet-20 × {resnet, mem-fixed, mem-learned}; LM-ResNet; Momentum | C-100 × {0,4,42} | 9 + 6 | R20+mem − R20; R20+mem − R32 (TOST) |

**Test A details.** Calibration on validation images 0–2,499, evaluation on 2,500–4,999. $p\in\{0.10,0.25,0.50\}$. A
masked forward that zeroes the branch per image is used for accuracy. It is exact, because eval-mode BN acts per sample.
Reproduction check: full-network accuracy equals the stored validation accuracy (error 0 on all checkpoints so far).
Batch-1 latency with real skipping is secondary, because the GPU is shared and a deployed gate needs one host synchronisation
per block.

**Checks before launch** (`compute_v1/test_setup.py`, `test_baselines.py`, CPU, synthetic): masked forward = model forward;
skip = phase-2 skip; MAC counts = phase-2 hooks; sequential calibration gives rate $p$ at every block; SD model in eval mode
= original, and in training with survival 1 = original; LM-ResNet with $k=0$, Momentum with $\gamma=0$ and AIG with all gates
open each reduce exactly to ResNet. All passed. GPU one-epoch smoke runs of all trainers passed.

**Disclosures.** A pre-launch pipeline check saw Test-A outcomes for 3 of 30 checkpoints (gate above random by +3 to +12 pp).
That check also found the calibration cascade, which was fixed because realised rates were wrong, not because of outcomes.
The GPU smoke check saw one more checkpoint. No protocol choice was tuned on these outcomes. The test split is untouched.

---

## 5. Results

*Status (18 Dec 2026, 14:15).* Test A: finished 17 Dec 17:02 (30/30 checkpoints) — final. Pilot B: stochastic-depth runs 8/9 (last,
Mem-learned seed 42, at epoch 29/100, expected ≈ 16:15 on 18 Dec); ConvNet-AIG 0/3 (after it, ≈ 8–9 h, around 01:00 on 19 Dec);
the skipping evaluation of the SD checkpoints (`run.sh gate-sd`), needed for the primary B contrast, not yet run (jem starts it).
Pilot C: ResNet-20 9/9; LM-ResNet / Momentum ResNet 0/6 (first run at epoch 82/100; all six ≈ 02:00 on 19 Dec).

### 5.1 Test A — history-gated skipping on trained checkpoints (final)

**Calibration and exactness.** Realized per-block skip rates on the evaluation half are 0.24–0.28 at $p=0.25$, giving
0.78–0.80 of full conv+linear MACs (0.91–0.92 at $p=0.10$, 0.58–0.59 at $p=0.50$). The masked forward equals the stored model on
all 30 checkpoints (max $|\Delta\text{logit}|=0$).

**Table A1.** Validation accuracy (%, images 2,500–4,999, mean of 5 seeds). Static 25 % rules: 0.795 of full MACs.

| Model | Full | EMA .10 | EMA .25 | EMA .50 | Rand .25 | Oracle .25 | Lesion 25 % | Sim 25 % | Distr. 25 % |
|---|---|---|---|---|---|---|---|---|---|
| C10 ResNet | 93.4 | 79.3 | 59.2 | 33.5 | 64.8 | 70.1 | 85.3 | 87.1 | 66.9 |
| C10 Mem-fixed | 92.8 | 78.8 | 59.3 | 35.6 | 55.6 | 62.0 | 86.3 | 72.2 | 28.4 |
| C10 Mem-learned | 93.1 | 80.5 | 64.0 | 42.4 | 58.3 | 66.7 | 88.4 | 88.1 | 33.5 |
| C100 ResNet | 70.2 | 55.9 | 37.9 | 12.7 | 34.3 | 41.3 | 48.4 | 45.7 | 36.8 |
| C100 Mem-fixed | 69.9 | 56.5 | 38.1 | 13.4 | 27.5 | 31.9 | 52.3 | 29.2 | 9.1 |
| C100 Mem-learned | 70.5 | 55.1 | 36.9 | 17.9 | 32.3 | 41.3 | 57.0 | 48.8 | 16.0 |

**Absolute cost.** Skipping 10 % of eligible block evaluations per image (8–9 % of MACs) costs 12.6–15.4 pp, and 25 % costs
29–34 pp. A ResNet-20 trained from scratch has 59 % of ResNet-32's MACs and loses only 1.4 pp on CIFAR-100 (Sec. 5.3), so
training-free per-image skipping is not competitive in absolute terms, whatever its ranking quality.

**Table A2.** Primary contrast: gate − rate-matched random accuracy (pp), mean [95 % CI] over 5 seeds; † Holm-adjusted $p<0.05$ (36).

| Model | EMA .10 | EMA .25 | EMA .50 | prev .10 | prev .25 | prev .50 |
|---|---|---|---|---|---|---|
| C10 ResNet | -5.0 [-8.0, -2.0] | -5.6 [-10.7, -0.6] | +1.4 [-4.3, +7.0] | -5.0 [-8.0, -2.0] | -5.6 [-10.7, -0.6] | +1.4 [-4.3, +7.0] |
| C10 Mem-fixed | -0.3 [-5.8, +5.2] | +3.7 [-5.8, +13.2] | +8.2 [-2.9, +19.3] | -0.9 [-5.7, +3.9] | +3.6 [-4.3, +11.5] | +8.1 [-2.7, +18.9] |
| C10 Mem-learned | +0.6 [-2.8, +4.1] | +5.7 [-2.9, +14.3] | +11.5 [+2.2, +20.9] | +0.6 [-2.9, +4.0] | +5.5 [-3.0, +14.0] | +11.4 [+2.2, +20.6] |
| C100 ResNet | -0.0 [-1.2, +1.2] | +3.6 [+2.3, +4.8]† | +1.3 [-1.0, +3.6] | -0.1 [-1.3, +1.2] | +3.6 [+2.3, +4.8]† | +1.3 [-1.0, +3.6] |
| C100 Mem-fixed | +5.7 [+3.6, +7.9] | +10.7 [+5.6, +15.8] | +5.4 [+1.1, +9.8] | +5.6 [+3.5, +7.7] | +10.7 [+6.2, +15.3] | +5.5 [+1.8, +9.2] |
| C100 Mem-learned | +1.1 [-1.7, +3.9] | +4.6 [-1.5, +10.7] | +6.3 [-0.3, +13.0] | +1.1 [-1.7, +3.8] | +4.5 [-1.6, +10.6] | +6.1 [-0.3, +12.5] |

28 of 36 contrasts are positive and 8 negative; 14 have an unadjusted 95 % CI excluding zero (10 positive, 4 negative), but only
**2 of 36 survive Holm** (CIFAR-100 ResNet, $p=0.25$, +3.6 pp, adjusted $p=0.046$). The largest effects are CIFAR-100 Mem-fixed
(+5.6 to +10.7 pp, unadjusted $p$ 0.002–0.025, Holm 0.06–0.68) and CIFAR-10 Mem-learned at $p=0.5$ (+11.5 pp). On CIFAR-10
ResNet the gate is *worse* than random at $p\le0.25$ (−5.0, −5.6 pp). EMA and prev differ by at most 0.7 pp in every cell, so more
history adds nothing measurable.

**The "oracle" is not an oracle.** The branch-norm score $o_l$ beats random in all 18 cells (+0.3 to +8.4 pp; CI above zero in 13),
but the history gate beats the oracle in 6 cells (e.g. CIFAR-100 Mem-fixed, $p=0.25$: 38.1 % vs 31.9 %). The size of a block's
update is a poor predictor of the harm of removing it; the bound (9) is loose, and the premise of Sec. 3.3 that a good score must
approximate $o_l$ does not hold.

**Static ranking dominates.** At equal MACs the lesion ranking [3] reaches 85.3–88.4 % (CIFAR-10) and 48.4–57.0 % (CIFAR-100),
against 59.2–64.0 % and 36.9–38.1 % for the history gate: **10–27 pp better**; sim-rank also beats the gate in 5 of 6 cells.
Table A3 shows why: harm is a property of the *block*.

**Table A3.** Single-block lesion drop (pp, calibration images 0–2,499, mean of 5 seeds; the lesion-rank statistic).

| Block (stage) | C10 Res | C10 MemF | C10 MemL | C100 Res | C100 MemF | C100 MemL |
|---|---|---|---|---|---|---|
| 1 (1) | 12.0 | 3.4 | 4.2 | 19.6 | 16.6 | 15.0 |
| 2 (1) | 3.0 | 2.8 | 2.5 | 7.3 | 11.9 | 7.3 |
| 3 (1) | 2.7 | 5.6 | 9.8 | 4.9 | 15.6 | 13.6 |
| 4 (1) | 9.8 | 41.2 | 30.2 | 17.1 | 33.3 | 43.4 |
| 6 (2) | 2.2 | 2.0 | 1.8 | 6.9 | 4.1 | 7.4 |
| 7 (2) | 1.5 | 1.6 | 0.8 | 6.1 | 5.7 | 3.9 |
| 8 (2) | 1.4 | 1.9 | 1.2 | 4.7 | 5.8 | 5.3 |
| 9 (2) | 1.6 | 3.0 | 1.5 | 4.8 | 13.2 | 7.8 |
| 11 (3) | 4.6 | 6.5 | 5.3 | 12.1 | 17.7 | 20.0 |
| 12 (3) | 4.2 | 6.6 | 8.9 | 13.9 | 17.0 | 12.3 |
| 13 (3) | 3.3 | 5.6 | 7.8 | 15.6 | 19.1 | 17.4 |
| 14 (3) | 8.3 | 25.1 | 28.4 | 11.8 | 41.6 | 14.0 |

Blocks 4 and 14 (last of stages 1 and 3) cost 8–43 pp each; blocks 6–8 cost 0.8–7.4 pp; within one model the most and least
critical block differ by a factor 4 (CIFAR-100 ResNet) to about 50. The per-block quantile gate must skip a fraction $p$ of the
images at *every* block, including 4 and 14; a static ranking never touches them. In Eq. (10) terms: the gate can only exploit
$\mathbb E[h_l\mid s_l<\tau_l]$ vs $\mathbb E[h_l]$ *within* a block, while most of the variation is in $\mathbb E[h_l]$
*between* blocks.

**Secondary (memory vs ResNet as a signal).** With the EMA gate, drop(memory) − drop(ResNet) is indistinguishable from zero in all 8
memory cells at $p=0.25$/0.5 (means −1.3 to +9.2 pp, all CIs include 0). With the static *distributed* 25 % rule memory models lose
much more (−21 to −38 pp, CI below zero in all 4 cells): that rule removes blocks 4, 9, 14, and 4 and 14 are where memory networks
concentrate their reliance. With lesion-rank, Mem-learned loses *less* than ResNet (CIFAR-10 +3.4/+7.0 pp at 25/50 %, CIFAR-100
+8.3/+11.0 pp; CI above zero in 3 of 4). Memory makes harm more concentrated: worse for uniform rules, better for a ranking.
Batch-1 latency was not measured (secondary; shared GPU).

### 5.2 Test B — stochastic depth ± memory, ConvNet-AIG (partial: SD 8/9, AIG 0/3)

**Table B1.** CIFAR-100, ResNet-32, test accuracy (%) at the best-validation epoch.

| Model | core (5 seeds) | SD-trained (finished seeds) | SD − core, paired [95 % CI] |
|---|---|---|---|
| ResNet | 69.40 | 68.73 ± 0.39 (n=3) | −0.65 [−1.15, −0.15] |
| Mem-fixed | 69.43 | 67.89 ± 0.62 (n=3) | −1.65 [−3.92, +0.63] |
| Mem-learned | 69.76 | 68.36 ± 0.01 (n=2) | −1.28 [−7.12, +4.56] |
| ConvNet-AIG ($t=0.7$) | — | [[RESULT: pending, 0/3]] | |
| Skipping on SD checkpoints (primary B) | — | [[RESULT: pending, gate-sd not run]] | |

Stochastic depth costs full-depth accuracy here (ResNet −0.65 pp, CI below zero; memory more); Huang et al. [17] found it helpful
for much deeper networks (110–1202 layers). At full depth memory + SD vs ResNet + SD: fixed −0.84 pp [−3.34, +1.66]; learned
−0.15 pp (n = 2, not interpretable).

**Table B2.** Learned memory coefficients, CIFAR-100 ResNet-32 (selected checkpoint): core (5 seeds) vs stochastic depth (2 seeds so far).

| Block | $s_k$ (SD) | $\eta$ core | $\beta$ core | $\eta$ SD | $\beta$ SD |
|---|---|---|---|---|---|
| 1 | 0.96 | 0.57 | +0.33 | 0.58 | -0.93 |
| 2 | 0.92 | 0.32 | +0.10 | 0.37 | -0.20 |
| 3 | 0.88 | 0.35 | +0.28 | 0.41 | +0.05 |
| 4 | 0.83 | 0.50 | +0.94 | 0.50 | +0.38 |
| 6 | 0.79 | 0.56 | -0.76 | 0.12 | -0.99 |
| 7 | 0.75 | 0.43 | +0.08 | 0.71 | -0.68 |
| 8 | 0.71 | 0.61 | +0.70 | 0.40 | -0.09 |
| 9 | 0.67 | 0.50 | +0.50 | 0.50 | +0.09 |
| 11 | 0.62 | 0.13 | -0.67 | 0.01 | -1.00 |
| 12 | 0.58 | 0.30 | -0.99 | 0.59 | -1.00 |
| 13 | 0.54 | 1.00 | +1.00 | 1.00 | +0.99 |
| 14 | 0.50 | 0.50 | +1.00 | 0.50 | +1.00 |

Prediction (13) holds in most blocks: under SD $\beta$ is lower in 9 of 12 blocks and reaches −0.93 to −1.00 at blocks 1, 6, 11, 12
(core +0.33, −0.76, −0.67, −0.99) — the optimizer does use the memory as an extrapolating substitute for a dropped update. It fails
where survival is lowest: blocks 13–14 ($s_k$ 0.54, 0.50) keep the core pattern $\eta_{13}\to1$, $\beta_{13},\beta_{14}\to+1$
(a shortcut from $x_{13}$). Blocks 4, 9, 14 keep $\eta=0.50$ (never read, consequence (i) of Sec. 3.7). Descriptive only at n = 2.

[[RESULT: primary B contrast drop(mem+SD) − drop(ResNet+SD) under distributed 25/50 % and EMA $p$ .25/.50 (needs gate-sd);
AIG accuracy at realized gate rate and MACs; final SD coefficients with seed 42.]]

### 5.3 Test C — ResNet-20 ± memory, LM-ResNet, Momentum ResNet (partial: 9/15)

**Table C1.** CIFAR-100, seeds 0, 4, 42; test accuracy (%) and paired differences (pp, [95 % CI]).

| Model | Test (mean ± SD) | Val. | − R20 ResNet | − R32 ResNet | TOST ±0.5 vs R32 |
|---|---|---|---|---|---|
| R20 ResNet | 68.02 ± 0.43 | 67.99 | | −1.36 [−2.82, +0.10] | different |
| R20 Mem-fixed | 67.37 ± 0.33 | 67.17 | −0.65 [−1.08, −0.22] | −2.01 [−3.05, −0.97] | different |
| R20 Mem-learned | 67.56 ± 0.25 | 68.43 | −0.46 [−1.45, +0.52] | −1.82 [−3.18, −0.47] | different |
| R20 LM-ResNet | [[RESULT: pending, 0/3]] | | | | |
| R20 Momentum | [[RESULT: pending, 0/3]] | | | | |
| R32 ResNet (5 seeds) | 69.40 ± 0.21 | 69.56 | | | |

History does not help at low depth, where (14) predicts the largest effect: fixed memory is 0.65 pp *below* ResNet-20 (CI below
zero), learned −0.46 pp (unresolved at n = 3). It does not replace 12 blocks: memory widens the gap to ResNet-32 (−1.8 to −2.0 pp).
ResNet-20 has 59 % of ResNet-32's MACs and parameters. The learned ResNet-20 coefficients repeat the ResNet-32 pattern (stage 3:
$\eta_7\to0.99$, $\beta_8\to+1.00$, shortcut from $x_7$; first eligible block of stage 2: $\beta=-0.63$).

[[RESULT: LM-ResNet and Momentum ResNet rows; learned $k$ per block; depth curve 20/32/62 with all arms.]]

---

## 6. Discussion

**Which assumption failed in A.** The gate needs (R1–R2) "a small recent change predicts a small next update" *and* "a small update
predicts a small harm". The second link fails first: the branch norm is a weak predictor of harm (the gate beats the "oracle" in 6
cells). Harm is dominated by *which* block is skipped (4–50× spread), and a uniform per-block budget spends its errors on the few
critical blocks. A per-image method must sit inside a block-dependent budget; on these data the budget alone (lesion rank) already
does better than per-image refinement could plausibly add, since the oracle − random headroom is only 0.3–8.4 pp.

**What B says so far.** The one mechanistic prediction already testable holds in most blocks: stochastic depth moves $\beta$ toward
−1, so the memory is used as an extrapolating substitute. Whether that makes skipping cheaper is the primary B contrast (pending); the
full-depth cost of SD (−0.65 pp for ResNet, more with memory) is the bar it has to clear.

**What C says so far.** The fixed-memory deficit at ResNet-20 (−0.65 pp) and the 1.8–2.0 pp gap to ResNet-32 are outside the
≈ ±1 pp resolution at n = 3; a scalar history does not substitute for depth here. LM-ResNet and Momentum are open.

**Compute vs latency.** No route has produced a MAC saving at equal accuracy, so the 1.7–1.9× batch-1 latency cost of memory has
nothing to offset.

| Option | What it would show | Cost |
|---|---|---|
| Stop A in its current form | Per-block quantile gating is dominated by static ranking at equal MACs; complete as a negative result | none |
| A′: history gate inside a lesion-ranked budget | Whether per-image history adds anything once critical blocks are protected | ≈ 1 h GPU, no training |
| Finish B: gate-sd + AIG | Primary B contrast; AIG as learned reference at equal rate | ≈ 1 h after B ends |
| Finish C; scale up only on a > 1 pp win | Whether LM/Momentum differ from ResNet-20 beyond n = 3 resolution | none until pilot ends |

**Open checks on prior work before writing up.** (i) A literature search specifically for training-free, history- or
similarity-based per-image block skipping in CNNs (the novelty claim of Test A rests on not finding one). (ii) Recent work on
stochastic depth for adaptive inference. (iii) Any independent multi-seed replication of LM-ResNet's depth-compression claim.

---

## 7. Conclusion

A training-free, history-based per-image skip gate does not reduce computation usefully in trained CIFAR ResNets: it is only weakly
better than random, and a static block ranking is far better at equal MACs, because harm is a property of blocks more than of images.
Stochastic depth drives the learned memory read toward extrapolation, as predicted, but whether that makes skipping cheaper is
pending; and a scalar depth history does not replace depth at ResNet-20. Nothing so far supports scaling any route up.
[[RESULT: final sentence after B and C finish.]]

---

## References

[1] S. Hooker, D. Erhan, P.-J. Kindermans, B. Kim, "A benchmark for interpretability methods in deep neural networks (ROAR)," NeurIPS 2019, arXiv:1806.10758.
[2] Z. Liu, M. Sun, T. Zhou, G. Huang, T. Darrell, "Rethinking the value of network pruning," ICLR 2019, arXiv:1810.05270.
[3] A. Veit, M. Wilber, S. Belongie, "Residual networks behave like ensembles of relatively shallow networks," NeurIPS 2016, arXiv:1605.06431.
[4] X. Wang, F. Yu, Z.-Y. Dou, T. Darrell, J. E. Gonzalez, "SkipNet: Learning dynamic routing in convolutional networks," ECCV 2018.
[5] Z. Wu et al., "BlockDrop: Dynamic inference paths in residual networks," CVPR 2018.
[6] A. Veit, S. Belongie, "Convolutional networks with adaptive inference graphs (ConvNet-AIG)," ECCV 2018.
[7] Y. Lu, A. Zhong, Q. Li, B. Dong, "Beyond finite layer neural networks: Bridging deep architectures and numerical differential equations (LM-ResNet)," ICML 2018, arXiv:1710.10121.
[8] K. Greff, R. K. Srivastava, J. Schmidhuber, "Highway and residual networks learn unrolled iterative estimation," ICLR 2017, arXiv:1612.07771.
[9] S. Jastrzębski et al., "Residual connections encourage iterative inference," ICLR 2018.
[10] A.-S. Cohen et al., "Scaling properties of deep residual networks," ICML 2021, arXiv:2105.12245.
[11] A. Graves, "Adaptive computation time for recurrent neural networks," arXiv:1603.08983, 2016.
[12] M. Figurnov et al., "Spatially adaptive computation time for residual networks," CVPR 2017.
[13] S. Teerapittayanon, B. McDanel, H. T. Kung, "BranchyNet: Fast inference via early exiting from deep neural networks," ICPR 2016.
[14] G. Huang et al., "Multi-scale dense networks for resource efficient image classification (MSDNet)," ICLR 2018.
[15] X. Men et al., "ShortGPT: Layers in large language models are more redundant than you expect," arXiv:2403.03853, 2024.
[16] L. Chen et al., "CLaSp: In-context layer skip for self-speculative decoding," 2025. *(check authors/venue before citing)*
[17] G. Huang, Y. Sun, Z. Liu, D. Sedra, K. Q. Weinberger, "Deep networks with stochastic depth," ECCV 2016, arXiv:1603.09382.
[18] A. Fan, E. Grave, A. Joulin, "Reducing Transformer depth on demand with structured dropout (LayerDrop)," ICLR 2020, arXiv:1909.11556.
[19] M. E. Sander, P. Ablin, M. Blondel, G. Peyré, "Momentum residual neural networks," ICML 2021, arXiv:2102.07870.
[20] H. Zhang, Y. N. Dauphin, T. Ma, "Fixup initialization: Residual learning without normalization," ICLR 2019, arXiv:1901.09321.
[21] E. Bengio, P.-L. Bacon, J. Pineau, D. Precup, "Conditional computation in neural networks for faster models," arXiv:1511.06297, 2015.
[22] Y. Bengio, N. Léonard, A. Courville, "Estimating or propagating gradients through stochastic neurons for conditional computation," arXiv:1308.3432, 2013.
[23] E. Jang, S. Gu, B. Poole, "Categorical reparameterization with Gumbel-softmax," ICLR 2017.
[24] C. J. Maddison, A. Mnih, Y. W. Teh, "The concrete distribution: A continuous relaxation of discrete random variables," ICLR 2017.
[25] W. E, "A proposal on machine learning via dynamical systems," Commun. Math. Stat. 5, 2017.
[26] E. Haber, L. Ruthotto, "Stable architectures for deep neural networks," Inverse Problems 34, 2017.
[27] L. Ruthotto, E. Haber, "Deep neural networks motivated by partial differential equations," J. Math. Imaging Vis. 62, 2020.
[28] R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, "Neural ordinary differential equations," NeurIPS 2018.
[29] G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger, "Densely connected convolutional networks," CVPR 2017.
[30] F. Yu, D. Wang, E. Shelhamer, T. Darrell, "Deep layer aggregation," CVPR 2018.
[31] J. Zhao, Y. Fang, G. Li, "Recurrence along depth: Deep convolutional neural networks with recurrent layer aggregation," NeurIPS 2021.
[32] R. K. Srivastava, K. Greff, J. Schmidhuber, "Training very deep networks," NeurIPS 2015.
[33] A. S. Morcos, D. G. T. Barrett, N. C. Rabinowitz, M. Botvinick, "On the importance of single directions for generalization," ICLR 2018.
[34] K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," CVPR 2016.
[35] K. He, X. Zhang, S. Ren, J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," ICCV 2015.
[36] S. Ioffe, C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," ICML 2015.
[37] A. Krizhevsky, "Learning multiple layers of features from tiny images," Tech. Rep., Univ. of Toronto, 2009.
[38] I. Loshchilov, F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," ICLR 2017.
[39] D. J. Schuirmann, "A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability," J. Pharmacokinet. Biopharm. 15, 1987.
[40] S. Holm, "A simple sequentially rejective multiple test procedure," Scand. J. Statist. 6, 1979.
[41] A. Gromov et al., "The unreasonable ineffectiveness of the deeper layers," arXiv:2403.17887, 2024.
[42] T. Schuster et al., "Confident adaptive language modeling (CALM)," NeurIPS 2022.
[43] M. Elhoushi et al., "LayerSkip: Enabling early exit inference and self-speculative decoding," ACL 2024.
[44] Y. Han et al., "Dynamic neural networks: A survey," IEEE TPAMI, 2021.
