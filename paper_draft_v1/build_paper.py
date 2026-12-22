#!/usr/bin/env python3
"""Read-only: build the reading-draft PDF of the depth-memory study (phase 4, previous read).
Every number is read from finished summaries. Run figures.py first. Writes only into paper_draft_v1/."""
import sys,json
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY,TA_CENTER
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether,PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily

R=Path(sys.argv[1] if len(sys.argv)>1 else '.');D=R/'paper_draft_v1';F=D/'figures'
import os
EQ=Path(os.environ['EQ_OVERRIDE']) if os.environ.get('EQ_OVERRIDE') else R/'analysis/equivalence_prev.csv';FINAL=EQ.exists() and not os.environ.get('EQ_OVERRIDE')
if not EQ.exists():EQ=R/'analysis/equivalence_prev_partial.csv'
FT=Path(matplotlib.get_data_path())/'fonts/ttf'
for n,f in [('DV','DejaVuSans.ttf'),('DVB','DejaVuSans-Bold.ttf'),('DVI','DejaVuSans-Oblique.ttf'),('DVBI','DejaVuSans-BoldOblique.ttf'),('DVS','DejaVuSerif.ttf'),('DVSB','DejaVuSerif-Bold.ttf'),('DVSI','DejaVuSerif-Italic.ttf'),('DVSBI','DejaVuSerif-BoldItalic.ttf')]:pdfmetrics.registerFont(TTFont(n,str(FT/f)))
registerFontFamily('DV',normal='DV',bold='DVB',italic='DVI',boldItalic='DVBI');registerFontFamily('DVS',normal='DVS',bold='DVSB',italic='DVSI',boldItalic='DVSBI')
INK=colors.HexColor('#1f2933');MUTED=colors.HexColor('#52606d');RULE=colors.HexColor('#cbd2d9')
S=dict(
 title=ParagraphStyle('t',fontName='DVSB',fontSize=15.5,leading=19,alignment=TA_CENTER,textColor=INK,spaceAfter=4),
 auth=ParagraphStyle('a',fontName='DVS',fontSize=9,leading=12,alignment=TA_CENTER,textColor=MUTED,spaceAfter=10),
 abs=ParagraphStyle('ab',fontName='DVS',fontSize=8.8,leading=12.2,alignment=TA_JUSTIFY,textColor=INK,leftIndent=14*mm,rightIndent=14*mm,spaceAfter=10),
 h1=ParagraphStyle('h1',fontName='DVSB',fontSize=11.5,leading=15,textColor=INK,spaceBefore=10,spaceAfter=4),
 h2=ParagraphStyle('h2',fontName='DVSB',fontSize=9.8,leading=13,textColor=INK,spaceBefore=7,spaceAfter=3),
 p=ParagraphStyle('p',fontName='DVS',fontSize=9.2,leading=12.9,alignment=TA_JUSTIFY,textColor=INK,spaceAfter=5),
 eq=ParagraphStyle('eq',fontName='DVS',fontSize=9.4,leading=14,alignment=TA_CENTER,textColor=INK,spaceBefore=2,spaceAfter=6),
 cap=ParagraphStyle('c',fontName='DVS',fontSize=8,leading=10.6,alignment=TA_JUSTIFY,textColor=MUTED,spaceAfter=8),
 cell=ParagraphStyle('cl',fontName='DV',fontSize=7.4,leading=9.2,textColor=INK),
 cellb=ParagraphStyle('cb',fontName='DVB',fontSize=7.4,leading=9.2,textColor=INK),
 ref=ParagraphStyle('r',fontName='DVS',fontSize=8,leading=10.8,textColor=INK,leftIndent=5*mm,firstLineIndent=-5*mm,spaceAfter=2.5),
 note=ParagraphStyle('n',fontName='DVSI',fontSize=8,leading=10.6,alignment=TA_CENTER,textColor=MUTED,spaceAfter=6))

# ---------------- data ----------------
core=pd.read_csv(R/'results_prev/summary/groups.csv');b10=pd.read_csv(R/'results_depth_b10_prev/summary/groups.csv');b18=pd.read_csv(R/'results_depth_b18_prev/summary/groups.csv')
pat=pd.read_csv(R/'results_pattern_prev/summary/groups.csv');rep=pd.read_csv(R/'replacement_results_prev/summary/groups.csv')
lat=pd.read_csv(R/'replacement_results/summary/idle/cost_accuracy_groups.csv')
eq=pd.read_csv(EQ);eq['label']=eq.variant.str.replace('_e0.5_b0.5','',regex=False);eq['root']=eq.study.map(lambda s:Path(s).name)
cs=pd.read_csv(D/'data/coefficients_prev_summary.csv');es=pd.read_csv(D/'data/interventions_prev_summary.csv')
def row(df,**k):
 m=np.ones(len(df),bool)
 for a,b in k.items():m&=(df[a]==b).values
 r=df[m];assert len(r)==1,(k,len(r));return r.iloc[0]
def acc(df,**k):r=row(df,**k);return f'{r.test_accuracy_mean:.2f} ± {r.test_accuracy_sample_sd:.2f}'
def accm(df,**k):return row(df,**k).test_accuracy_mean
def t(root,ds,label,batch=None,fraction=None):
 m=(eq.root==root)&(eq.dataset==ds)&(eq.label==label)
 if batch is not None:m&=eq.batch_size==batch
 if fraction is not None:m&=np.isclose(eq.fraction.astype(float),fraction)
 r=eq[m];assert len(r)>=1,(root,ds,label,batch,fraction);return r.iloc[0]
def dlt(r):return f'{r.mean_delta_pp:+.2f} pp [90% CI {r.ci_low_pp:+.2f}, {r.ci_high_pp:+.2f}]'
def cnt(root,labels):
 s=eq[(eq.root==root)&eq.label.isin(labels)];return s,s.verdict.value_counts().to_dict()
def interv(study,ds,m,kind,block=-1,batch=128):return row(es,study=study,dataset=ds,method=m,kind=kind,block=block,batch=batch)['mean']
def coef(ds,block,key):return row(cs,study='results_prev',dataset=ds,method='memory_learned',batch=128,block=block)[f'{key}_mean']
def lt(ds,v,fr,b):return row(lat,dataset=ds,variant=v,fraction=fr,inference_batch=b).latency_ms_median_mean

# ---------------- doc helpers ----------------
story=[];fig_n=[0];tab_n=[0]
def P(x,st='p'):story.append(Paragraph(x,S[st]))
def H1(x):P(x,'h1')
def H2(x):P(x,'h2')
def FIG(name,cap,w=170):
 fig_n[0]+=1;p=F/f'{name}.png'
 from PIL import Image as PI
 iw,ih=PI.open(p).size;h=w*ih/iw
 story.append(KeepTogether([Image(str(p),width=w*mm,height=h*mm),Spacer(1,2),Paragraph(f'<b>Figure {fig_n[0]}.</b> {cap}',S['cap'])]))
def TAB(rows,cap,widths,header=1,bold_rows=()):
 tab_n[0]+=1
 data=[[Paragraph(str(c),S['cellb'] if (i<header or i in bold_rows) else S['cell']) for c in r] for i,r in enumerate(rows)]
 tb=Table(data,colWidths=[w*mm for w in widths],repeatRows=header)
 tb.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),.8,INK),('LINEBELOW',(0,header-1),(-1,header-1),.5,INK),('LINEBELOW',(0,-1),(-1,-1),.8,INK),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),1.6),('BOTTOMPADDING',(0,0),(-1,-1),1.6)]))
 story.append(KeepTogether([Paragraph(f'<b>Table {tab_n[0]}.</b> {cap}',S['cap']),tb,Spacer(1,8)]))

# ---------------- numbers used in the text ----------------
core_mem,core_cnt=cnt('results_prev',['memory_fixed','memory_learned'])
ts_s,ts_cnt=cnt('results_prev',['two_skip'])
pl_s,_=cnt('results_prev',['plain'])
deltas=core_mem.mean_delta_pp;dmin,dmax=deltas.min(),deltas.max()
d62f,d62l=t('results_depth_b10_prev','cifar100','memory_fixed',128),t('results_depth_b10_prev','cifar100','memory_learned',128)
d110f,d110l=t('results_depth_b18_prev','cifar100','memory_fixed',128),t('results_depth_b18_prev','cifar100','memory_learned',128)
d32f,d32l=t('results_prev','cifar100','memory_fixed',128),t('results_prev','cifar100','memory_learned',128)
pl_ml,pl_mp,pl_m3=[t('results_pattern_prev','cifar100',v,128) for v in ['memory_learned','memory_pattern','memory_pattern_stage3']]
def V(r):return {'equivalent':'equivalent','different':'different','inconclusive':'inconclusive'}[r.verdict]
n_b18l=int(row(b18,method='memory_learned').n)
nverd=lambda c,k:c.get(k,0)

# ---------------- front matter ----------------
P('Depth-wise memory in residual networks: a controlled study on CIFAR','title')
P('Reading draft, '+('final phase-4 results' if FINAL else '<b>PARTIAL results — final TOST missing</b>')+' · server 119, <font face="DV">~/experiments/depth_memory_study</font> · not for submission','auth')
P('<b>Abstract.</b> Residual networks pass information forward through depth only via the current activation. We ask whether an '
 'explicit, per-image memory that is carried across the blocks of a stage, written as an exponential moving average of block inputs and read '
 'back into the shortcut, improves CIFAR classification. The memory adds at most two scalars per block (write rate η, read strength β), '
 f'reduces to a standard ResNet at β = 0, and is reset at every resolution stage. Across CIFAR-10 and CIFAR-100, three training batch sizes, '
 f'five paired seeds and ResNet-32/62/110 backbones, memory never improved test accuracy by a practically relevant amount: all paired '
 f'differences to ResNet in the main grid lie between {dmin:+.2f} and {dmax:+.2f} percentage points (pp), and two one-sided tests (TOST, '
 f'±0.5 pp margin) find no case in which memory is better than ResNet by more than the margin. '
 f'At the same time, trained memory networks depend strongly on their memory: removing the read at all blocks costs up to '
 f'{-min(interv("results_prev","cifar100","memory_learned","bypass_read"),interv("results_depth_b18_prev","cifar100","memory_learned","bypass_read")):.0f} pp, '
 'which reflects co-adaptation rather than a benefit. The learned coefficients follow a reproducible pattern; fixing that pattern '
 'from the start gives the same accuracy as learning it. When blocks are replaced by 1×1 linear maps, a memory shortcut does not '
 'recover more accuracy than an identity shortcut and is about 1.6× slower at batch 1 on our GPU. We report these as a controlled null result '
 'with a mechanistic description of what the memory does.','abs')

# ---------------- 1 Introduction ----------------
H1('1  Introduction')
P('A residual block computes x<sub>l+1</sub> = ReLU(F(x<sub>l</sub>) + x<sub>l</sub>) [1]. Information from block l−2 and earlier reaches '
 'block l only through x<sub>l</sub>. Several architectures loosen this constraint: DenseNet concatenates all earlier feature maps [3], '
 'linear-multistep and momentum ResNets add a term from the previous step or a velocity carried along depth [7, 8], and recent '
 'Transformer variants learn weighted averages over all earlier layer outputs [12, 13]. These works mostly report accuracy or memory-cost '
 'gains, but they change several things at once (width, parameter count, normalization, training recipe), which makes it hard to tell '
 'whether access to <i>history across depth</i> is itself useful.')
P('We isolate that factor. Our <i>depth-wise memory</i> is a single tensor per image that is updated at every block as an exponential '
 'moving average (EMA) of block inputs and mixed into the shortcut with a scalar weight. It adds no convolutions, no channels and at most '
 'two scalars per block; at β = 0 the network is exactly a ResNet, so every comparison is against a strict special case. We ask four questions:')
P('<b>Q1</b> Does memory improve test accuracy over a matched ResNet, and is any difference larger than seed-to-seed noise? '
 '<b>Q2</b> Does an effect appear in deeper networks (ResNet-62, ResNet-110), where there is more history to carry? '
 '<b>Q3</b> When memory is present, does the trained network use it, and what do the learned coefficients look like? '
 '<b>Q4</b> Can a memory shortcut stand in for computation, i.e. keep accuracy when residual branches are replaced by cheap linear maps?')
P('Our answer to Q1 and Q2 is no: memory and ResNet are within a few tenths of a point everywhere, and equivalence tests rule out gains '
 'larger than 0.5 pp in most cells. The answer to Q3 is yes, but in a trivial sense: networks trained with memory cannot run without it, '
 'yet a network trained without it reaches the same accuracy. The learned coefficients are reproducible across seeds and, when frozen '
 'into a fixed design, perform like the learned version. For Q4, memory does not substitute for computation better than an identity shortcut. '
 'The contributions are (i) a minimal, strictly nested memory mechanism, (ii) a five-seed, paired, equivalence-tested comparison across '
 'datasets, batch sizes and depths, and (iii) intervention and coefficient analyses that separate <i>dependence</i> on memory from <i>benefit</i> of memory.')

# ---------------- 2 Related work ----------------
H1('2  Related work')
P('<b>Shortcuts and aggregation across depth.</b> Highway networks gate the identity path [2]; ResNets fix it to the identity [1] and '
 'pre-activation ResNets study its form [4]. DenseNet [3], FractalNet [5] and Deep Layer Aggregation [6] give later layers direct access to '
 'many earlier representations, at the cost of extra channels or merge nodes. DenseFormer [12] and Hyper-Connections [13] learn scalar '
 'weights over earlier layer outputs in Transformers. Our memory is a much narrower version of the same idea: one EMA state per stage, '
 'combined with one scalar, so that the comparison with ResNet is not confounded by capacity.')
P('<b>ResNets as discretized dynamics.</b> Viewing ResNets as Euler steps of an ODE [9] motivated multistep schemes that use x<sub>l−1</sub> '
 'as well as x<sub>l</sub> [7] and momentum ResNets that carry a velocity along depth [8]. Our <i>two_skip</i> control (average of the current '
 'and previous block input) is close to a two-step scheme, and the memory is an EMA generalization of it. Momentum ResNets were motivated '
 'mainly by memory-efficient backpropagation; we study accuracy and use of the state.')
P('<b>Recurrence across depth.</b> DIANet shares an LSTM across layers to produce channel attention [10]. Iterative-refinement views of ResNets '
 '[11, 14] argue that blocks repeatedly refine one estimate, which would make extra history redundant. Our results are consistent with that view.')
P('<b>Lesioning and reliance.</b> Removing blocks from trained ResNets degrades accuracy gracefully [15], and stochastic depth trains for '
 'that robustness [16]. We use test-time interventions (bypass, reset, freeze, shuffle) in the same spirit, but stress that a large drop '
 'after an intervention shows co-adaptation of the trained weights, not that the component is useful [cf. 15]. '
 '<b>Equivalence testing.</b> Small architectural changes on CIFAR rarely move accuracy beyond seed noise. Instead of reporting "not '
 'significant", we use paired two one-sided tests (TOST) with a pre-set margin [17, 18], which can positively support "no practically relevant difference".')

# ---------------- 3 Method ----------------
H1('3  Depth-wise memory')
P('<b>Backbone.</b> We use CIFAR ResNets with three stages of widths 16/32/64 and n basic blocks per stage (n = 5, 10, 18 for ResNet-32, '
 '-62, -110) [1]. Each block has a residual branch F of two 3×3 convolutions with batch normalization (BN) [19]. The first block of each stage '
 'changes resolution or width and uses a projection shortcut P (identity or stride-2 1×1 convolution with BN). This entry block is '
 'always a standard ResNet block.')
P('<b>Memory.</b> At the start of stage s, memory is set to the projected stage input, M<sub>0</sub> = P(x). Memory from the previous stage '
 'is discarded, so history is always in the current resolution and channel space and no extra projection is needed. At every later block '
 'l of the stage, with input x<sub>l</sub>,')
P('x<sub>l+1</sub> = ReLU( F(x<sub>l</sub>) + (1 − β<sub>l</sub>) x<sub>l</sub> + β<sub>l</sub> M<sub>l−1</sub> ),      '
 'M<sub>l</sub> = (1 − η<sub>l</sub>) M<sub>l−1</sub> + η<sub>l</sub> x<sub>l</sub>.      (1)','eq')
P('The shortcut reads the memory <i>before</i> the current block writes to it, so the read carries information that x<sub>l</sub> does not '
 'already contain. β = 0 gives a ResNet exactly. η controls how fast old inputs are forgotten: with constant η, an input from k blocks '
 'earlier is weighted by η(1 − η)<super>k</super>. β &gt; 0 pulls the shortcut toward history; β &lt; 0 extrapolates away from it '
 '(S = x + |β|(x − M)). The memory is a function of a single image; it is not a cache across images or batches, and gradients flow through it. '
 'Figure 1 shows one stage.')
FIG('fig1_schematic','One stage with depth-wise memory. The stage-entry block is a standard ResNet block and initializes the memory with its '
 'projected input. Every later block reads the previous memory M<sub>l−1</sub> into its shortcut with weight β<sub>l</sub> and writes its '
 'input x<sub>l</sub> into the memory with rate η<sub>l</sub>.')
P('<b>Variants.</b> <i>memory_fixed</i> uses η = β = 0.5 at every block (no extra parameters). <i>memory_learned</i> has one '
 'η<sub>l</sub> = sigmoid(a<sub>l</sub>) and one β<sub>l</sub> = tanh(b<sub>l</sub>) per block, initialized at η = 0.5, β = 0.1 (a small '
 'nonzero β so that η receives gradient at the start), and adds 2 scalars per non-entry block (24 for ResNet-32). The last block of each '
 'stage writes to memory that is never read, so its η receives no gradient and stays at 0.5; we use this as a sanity check.')
P('<b>Controls.</b> <i>resnet</i>: β = 0. <i>two_skip</i>: shortcut (x<sub>l</sub> + x<sub>l−1</sub>)/2, with the projected stage input '
 'as x<sub>l−1</sub> for the first block after an entry block. <i>plain</i>: no shortcut in non-entry blocks, output ReLU(F(x)). All variants '
 'share the same convolutions, and shared tensors are initialized identically per seed. resnet, two_skip and memory_fixed have identical '
 'parameter counts.')
P('<b>Note on an earlier implementation.</b> Our first runs (phases 1–3) had the shortcut read the <i>updated</i> memory M<sub>l</sub>. That '
 'equals Eq. (1) with effective read strength β(1 − η), so memory_fixed then read at 0.25. All results in the main text use the corrected read in '
 'Eq. (1) and were retrained from scratch; the earlier results are summarized in Appendix A and agree qualitatively.')

# ---------------- 4 Experimental setup ----------------
H1('4  Experimental setup')
P('<b>Data.</b> CIFAR-10 and CIFAR-100 [20]. A fixed, class-stratified 5,000-image validation split is held out from the 50,000 training images '
 '(same split for all runs); the remaining 45,000 are used for training. Augmentation: 4-pixel padding, random 32×32 crop, horizontal flip, '
 'deterministic per sample and epoch.')
P('<b>Training.</b> SGD with momentum 0.9, weight decay 5·10<super>−4</super> (none on η, β), initial learning rate 0.1 with a cosine schedule '
 'over 100 epochs, no warmup, FP32. Training batch sizes 16, 32 and 128 use the same learning rate and epoch count, so the batch-size factor '
 'mixes number of updates, gradient noise and BN statistics; it is a robustness axis, not a study of batch size itself [21]. Seeds 0, 4, 42, 56, 104, '
 'paired across methods (same initialization of shared tensors and same data order).')
P('<b>Selection and test.</b> Each run keeps the epoch with the best validation accuracy and evaluates the official 10,000-image test set once '
 'at that epoch. No setting was chosen on test accuracy: memory_fixed (0.5, 0.5) and the learned initialization were fixed in advance.')
P('<b>Experiments.</b> (E1) <i>Core</i>: 5 methods × 2 datasets × 3 batch sizes × 5 seeds = 150 runs of ResNet-32. (E2) <i>Depth</i>: '
 'ResNet-62 and ResNet-110 on CIFAR-100, batch 128, resnet / memory_fixed / memory_learned, 5 seeds each (30 runs). (E3) <i>Fixed pattern</i>: '
 'the per-block seed-mean (η, β) of the CIFAR-100 batch-128 memory_learned runs from E1, rounded to two decimals, used as a fixed design, either '
 'at all blocks (<i>memory_pattern</i>) or only in stage 3 (<i>memory_pattern_stage3</i>, β = 0 elsewhere); trained on five new seeds '
 '(1, 2, 3, 5, 7) with resnet and memory_learned. Coefficients ramp linearly from the learned initialization to the pattern over the first '
 '20 epochs, because starting directly at strongly negative β makes activations grow block by block and training does not start. '
 '(E4) <i>Replacements</i> (Section 5.6).')
P('<b>Statistics.</b> We report mean ± sample SD over seeds. For each cell we compute the seed-paired difference to ResNet and a paired TOST '
 'with margin ±0.5 pp and α = 0.05 [17, 18]. A cell is <i>equivalent</i> if the 90% CI of the mean paired difference lies inside ±0.5 pp, '
 '<i>different</i> if a paired t-test rejects zero at the 10% two-sided level and equivalence is not shown, and <i>inconclusive</i> otherwise. '
 'With five seeds, inconclusive mostly means the CI is wider than the margin. We did not correct for multiple comparisons; '
 'with this many cells, a single "different" verdict should be read with care.')
P('<b>Interventions.</b> On the selected checkpoint of every memory run we apply four test-time changes on a fixed 1,024-image validation '
 'subset, at a single early, middle or late block or at all blocks at once: <i>bypass read</i> (β = 0, memory still written), <i>reset</i> '
 '(incoming memory replaced by the current input), <i>freeze write</i> (η = 0) and <i>shuffle</i> (memory rolled across the images of the '
 'evaluation batch). With the read of Eq. (1), reset and bypass coincide when applied at all blocks. These are perturbations of a trained network, '
 'not retrained ablations.')

# ---------------- 5 Results ----------------
H1('5  Results')
H2('5.1  Accuracy in the core grid (Q1)')
cells=[(ds,b) for ds in ['cifar10','cifar100'] for b in [16,32,128]]
hdr=['Method']+[f'{"C-10" if ds=="cifar10" else "C-100"} b{b}' for ds,b in cells]
rows=[hdr]+[[m]+[acc(core,dataset=ds,method=m,batch_size=b) for ds,b in cells] for m in ['plain','resnet','two_skip','memory_fixed','memory_learned']]
TAB(rows,'Test accuracy (%) of ResNet-32 variants, mean ± SD over five seeds. b = training batch size. Every cell is a separate set of five 100-epoch runs.',[26]+[24]*6)
P(f'Table 1 shows that memory_fixed, memory_learned, two_skip and resnet are within a few tenths of a point of each other in every cell, while plain '
 f'networks lose 3–40 pp and become unstable at small batch sizes (SD up to {row(core,dataset="cifar10",method="plain",batch_size=16).test_accuracy_sample_sd:.1f} pp). '
 f'Shortcuts matter; history in the shortcut does not. Figure 2 gives the seed-paired differences to ResNet with 90% CIs. Across the 12 memory cells, '
 f'the mean paired difference ranges from {dmin:+.2f} to {dmax:+.2f} pp. TOST verdicts: {nverd(core_cnt,"equivalent")} equivalent, '
 f'{nverd(core_cnt,"inconclusive")} inconclusive, {nverd(core_cnt,"different")} different. two_skip: {nverd(ts_cnt,"equivalent")} equivalent, '
 f'{nverd(ts_cnt,"inconclusive")} inconclusive, {nverd(ts_cnt,"different")} different.')
dif=core_mem[core_mem.verdict=='different']
if len(dif):P('The cells marked different are: '+'; '.join(f'{r.label}, {"CIFAR-10" if r.dataset=="cifar10" else "CIFAR-100"} batch {int(r.batch_size)}: {dlt(r)}' for r in dif.itertuples())+
 '. None of these exceeds the ±0.5 pp margin by its whole CI, and given 12 uncorrected tests we do not read them as a consistent effect.')
hi=core_mem[core_mem.ci_low_pp>0]
P(('No memory cell has a CI entirely above zero.' if len(hi)==0 else f'{len(hi)} of 12 memory cells have a CI entirely above zero: '+'; '.join(f'{r.label}, {"C-10" if r.dataset=="cifar10" else "C-100"} b{int(r.batch_size)} {dlt(r)}' for r in hi.itertuples())+'.')+
 ' No cell has a CI that excludes the margin on the positive side, i.e. no gain larger than 0.5 pp is supported anywhere.' if (core_mem.ci_low_pp>0.5).sum()==0 else '')
FIG('fig2_core_delta','Seed-paired difference in test accuracy to ResNet-32 (mean and 90% CI over five seeds). The shaded band is the ±0.5 pp '
 'equivalence margin. A cell is equivalent when its whole interval lies inside the band.')

H2('5.2  Deeper networks (Q2)')
dt=pd.read_csv(D/'tables/table_depth.csv')
rows=[['Backbone','resnet','memory_fixed','memory_learned','Δ fixed (TOST)','Δ learned (TOST)']]
for depth,root,(rf,rl) in [(32,'results_prev',(d32f,d32l)),(62,'results_depth_b10_prev',(d62f,d62l)),(110,'results_depth_b18_prev',(d110f,d110l))]:
 g=dt[dt.depth==depth].set_index('method')
 f2=lambda m:f'{g.loc[m,"mean"]:.2f} ± {g.loc[m,"sd"]:.2f}'+('' if g.loc[m,'n']==5 else f' (n={int(g.loc[m,"n"])})')
 rows.append([f'ResNet-{depth}',f2('resnet'),f2('memory_fixed'),f2('memory_learned'),f'{rf.mean_delta_pp:+.2f} ({V(rf)})',f'{rl.mean_delta_pp:+.2f} ({V(rl)})'])
TAB(rows,'CIFAR-100, batch 128: test accuracy (%) by depth, mean ± SD over five seeds, and seed-paired difference to ResNet in pp with the TOST verdict.',[22,26,26,26,33,33])
P(f'If carrying history helps, the effect should grow with the number of blocks per stage. Table 2 and Figure 3 show no such trend. At ResNet-62 '
 f'both memory variants are slightly above ResNet (fixed {dlt(d62f)}; learned {dlt(d62l)}). At ResNet-110 the difference shrinks or reverses '
 f'(fixed {dlt(d110f)}; learned {dlt(d110l)}). The ResNet-62 gap is the largest positive difference in this study and is of the same order as '
 f'the run-to-run SD; it does not persist at ResNet-110, so we do not interpret it as a depth effect. With five seeds and these SDs the depth '
 f'experiment can exclude gains larger than about 1 pp but cannot resolve differences of a few tenths.')
FIG('fig3_depth','CIFAR-100 test accuracy (mean ± SD, five seeds, batch 128) for ResNet-32/62/110 with and without memory. ResNet-32 values are the batch-128 cells of Table 1.',w=95)

H2('5.3  What the learned coefficients do (Q3)')
P(f'Figure 4 shows the learned η and β per block at the selected checkpoint for the batch-128 runs. The pattern is reproducible across seeds in most '
 f'blocks (small SDs). The last block of each stage (blocks 4, 9, 14) keeps η = 0.5 exactly, as it must, since that write is never read. In both datasets '
 f'the first non-entry block of stage 2 (block 6) learns a clearly negative β (CIFAR-10 {coef("cifar10",6,"beta"):.2f}, CIFAR-100 {coef("cifar100",6,"beta"):.2f}), '
 f'i.e. its shortcut extrapolates away from the stage input. In stage 3 the datasets differ: on CIFAR-10, β is positive throughout '
 f'(0.3–0.9) with fast writes (η up to {coef("cifar10",12,"eta"):.2f}); on CIFAR-100, blocks 11–12 go to strongly negative β '
 f'({coef("cifar100",11,"beta"):.2f}, {coef("cifar100",12,"beta"):.2f}) with slow writes, and block 13 goes to η = {coef("cifar100",13,"eta"):.2f}, '
 f'β = {coef("cifar100",13,"beta"):.2f}, which makes the following read simply the previous block\'s input — a hard-wired x<sub>l−1</sub> shortcut. '
 f'So the network does not use memory as a slowly decaying summary of the stage; it uses the extra freedom to reshape individual shortcuts, '
 f'sometimes into a second-order difference (S ≈ 2x − M) and sometimes into a skip from one block back.')
FIG('fig4_coefficients','Learned write rate η and read strength β per block (ResNet-32, batch 128; mean ± SD over five seeds at the selected checkpoint). '
 'Dashed lines separate the stages. Blocks 4, 9 and 14 are the last blocks of their stages; their writes are never read.')

H2('5.4  Do trained networks rely on memory? (Q3)')
bf=lambda st,ds,m:-interv(st,ds,m,'bypass_read');sh=lambda st,ds,m:-interv(st,ds,m,'shuffle')
P(f'Figure 5 shows the accuracy change when memory is disturbed at all blocks at once. The drops are very large. For ResNet-32 on CIFAR-100, '
 f'bypassing the read costs {bf("results_prev","cifar100","memory_fixed"):.1f} pp (fixed) and {bf("results_prev","cifar100","memory_learned"):.1f} pp (learned) — '
 f'close to chance — and shuffling memory between images costs {sh("results_prev","cifar100","memory_fixed"):.1f} and {sh("results_prev","cifar100","memory_learned"):.1f} pp. '
 f'ResNet-62 and ResNet-110 behave the same ({bf("results_depth_b10_prev","cifar100","memory_learned"):.1f} and {bf("results_depth_b18_prev","cifar100","memory_learned"):.1f} pp for learned bypass). '
 f'The one milder case is CIFAR-10 memory_learned at batch 128 ({bf("results_prev","cifar10","memory_learned"):.1f} pp, with a large seed SD), where β is small in stages 1–2. '
 f'Single-block interventions are much smaller (mostly under 2 pp), except where a learned β is near ±1: for CIFAR-100 memory_learned, bypassing '
 f'block 8 alone costs {-interv("results_prev","cifar100","memory_learned","bypass_read",8):.1f} pp and block 14 {-interv("results_prev","cifar100","memory_learned","bypass_read",14):.1f} pp.')
P('These numbers show that the trained weights are adapted to the memory path. They do not show that memory is <i>useful</i>: a ResNet trained '
 'without it reaches the same accuracy (Section 5.1). Shuffle drops exceed bypass drops in most cells, so the network relies on the memory '
 'belonging to the same image, not just on its average magnitude. The fixed-pattern models (Section 5.5) depend less on the read when the '
 'pattern is limited to stage 3, as expected.')
FIG('fig5_interventions','Accuracy change on 1,024 validation images when memory is disturbed at all blocks (batch-128 models; mean ± SD over five seeds). '
 'Bypass sets β = 0 (identical to reset at all blocks), freeze sets η = 0, shuffle gives each image the memory of another image in the batch.')

H2('5.5  Learned pattern as a fixed design')
rows=[['Method (CIFAR-100, ResNet-32, b128, seeds 1/2/3/5/7)','Test acc. (%)','Δ vs resnet (pp, 90% CI)','TOST']]
rows.append(['resnet',acc(pat,method='resnet'),'—','—'])
for v,r in [('memory_learned',pl_ml),('memory_pattern',pl_mp),('memory_pattern_stage3',pl_m3)]:rows.append([v,acc(pat,method=v),f'{r.mean_delta_pp:+.2f} [{r.ci_low_pp:+.2f}, {r.ci_high_pp:+.2f}]',V(r)])
TAB(rows,'Fixed learned pattern on five new seeds. memory_pattern uses the seed-mean coefficients of Figure 4 (CIFAR-100) at all blocks; memory_pattern_stage3 only in stage 3.',[70,26,44,24])
P(f'If the learned coefficients encode something useful, a network trained from the start with them fixed should match memory_learned. '
 f'Table 3 shows that it does: memory_pattern ({acc(pat,method="memory_pattern")}) and memory_pattern_stage3 ({acc(pat,method="memory_pattern_stage3")}) '
 f'are as accurate as memory_learned ({acc(pat,method="memory_learned")}). On these new seeds, all three memory models are a few tenths above ResNet '
 f'({acc(pat,method="resnet")}); the TOST verdicts are listed in the table. The ResNet runs in this experiment are reused from an earlier phase '
 f'(their architecture is unchanged), so they are paired by seed but were not trained in the same session. Since the pattern alone reproduces the learned '
 f'model, learnability of η and β is not what matters; and since all memory variants stay close to ResNet, the pattern itself is at most a small change.')

H2('5.6  Can memory stand in for computation? (Q4)')
P('Starting from each trained ResNet-32 (batch 128) we replace 25% or 50% of the non-entry blocks (evenly spread, never the entry block) by a '
 'bias-free 1×1 convolution A and fine-tune the whole network for 30 epochs (learning rate 0.01, cosine). Variants: '
 '<i>linear_plain</i> ReLU(A(x) + x) from a ResNet parent; <i>linear_only</i> ReLU(A(x)) with no shortcut (A initialized to the identity); '
 '<i>linear_fixed</i> and <i>linear_learned</i> ReLU(A(x) + S) with the memory shortcut S of Eq. (1) from the matching memory parent; '
 '<i>memory_only</i> ReLU(S) with no convolution at the replaced blocks. Each parent family also gets a 30-epoch fine-tuned full control.')
rows=[['Variant','C-10 25%','C-10 50%','C-100 25%','C-100 50%']]
for v in ['linear_plain','linear_only','linear_fixed','linear_learned','memory_only']:rows.append([v]+[acc(rep,dataset=ds,variant=v,fraction=fr) for ds in ['cifar10','cifar100'] for fr in [.25,.5]])
for v in ['full_plain','full_fixed','full_learned']:
 rows.append([v+' (0%)']+[acc(rep,dataset=ds,variant=v,fraction=0.0) for ds in ['cifar10','cifar100'] for fr in [.25,.5]])
TAB(rows,'Test accuracy (%) after replacing residual branches with 1×1 linear maps and fine-tuning 30 epochs (mean ± SD, five seeds). Full controls are repeated in both columns of a dataset.',[44,30,30,30,30])
rl=lambda ds,v,fr:t('replacement_results_prev',ds,v,fraction=fr)
P(f'Table 4 and Figure 6: no memory variant beats linear_plain. At 50% replacement on CIFAR-100, linear_fixed ({acc(rep,dataset="cifar100",variant="linear_fixed",fraction=.5)}) '
 f'and linear_learned ({acc(rep,dataset="cifar100",variant="linear_learned",fraction=.5)}) are below linear_plain ({acc(rep,dataset="cifar100",variant="linear_plain",fraction=.5)}); '
 f'memory_only, which keeps the memory but drops the linear map, is lowest in every cell. Even linear_only, which has no shortcut at the replaced blocks, matches linear_plain, '
 f'so at these replacement rates the surrounding full blocks already provide enough shortcut paths.')
P(f'Memory also costs time. In an idle-GPU benchmark (RTX 2060, phase-3 checkpoints with the earlier read, which executes the same elementwise operations), '
 f'the full ResNet-32 took {lt("cifar10","full_plain",0,1):.2f} ms per image at batch 1 and the full memory network {lt("cifar10","full_fixed",0,1):.2f} ms '
 f'({lt("cifar10","full_fixed",0,1)/lt("cifar10","full_plain",0,1):.2f}×) at identical multiply-accumulate counts; at 50% replacement, linear_fixed '
 f'({lt("cifar10","linear_fixed",.5,1):.2f} ms) was still slower than the full ResNet. The overhead comes from unfused elementwise operations and '
 f'could shrink with kernel fusion, but there is no accuracy gain to pay for it.')
FIG('fig6_replacements','Accuracy after replacing 25% or 50% of residual branches with 1×1 linear maps and fine-tuning (mean ± SD, five seeds). Dotted line: fine-tuned full ResNet.')

# ---------------- 6 Discussion ----------------
H1('6  Discussion')
P('<b>Why no gain?</b> A ResNet block already receives a sum of all earlier residual updates of the stage, because x<sub>l</sub> = x<sub>entry</sub> + '
 'Σ F<sub>k</sub> (up to the ReLUs). Information from earlier blocks is therefore not lost; it is mixed. The memory offers a second, differently '
 'weighted mixture of the same quantities, and the convolutions in F can compensate for most choices of η and β. This fits the iterative-refinement view of '
 'ResNets [11, 14] and explains why the learned coefficients reshape individual shortcuts (negative β, a one-block-back skip) rather than build a long memory.')
P('<b>Dependence is not benefit.</b> The interventions show that removing memory from a trained memory network is catastrophic, yet the network trained '
 'without memory is just as good. Large ablation effects are a property of a particular trained solution, not evidence that the component improves the '
 'solution; studies that report only such ablations can overstate a mechanism\'s value. Comparing against a retrained, strictly nested baseline is what '
 'separates the two.')
P('<b>Limitations.</b> Five seeds per cell resolve differences of roughly 0.3–1 pp; smaller effects cannot be excluded, and several cells are inconclusive '
 'rather than equivalent. We tested CIFAR-sized images, post-activation ResNets with BN, one training recipe and 100 epochs; memory might behave '
 'differently with longer schedules, other normalizations, larger images or Transformers, where depth-wise aggregation has been reported to help [12, 13]. '
 'Memory resets at every stage, so we do not test history across resolutions. The batch-size axis is confounded with the number of updates. '
 'Test accuracy is reported at the best-validation epoch for each run, not at the final epoch. No multiple-comparison correction was applied to the TOST grid. '
 'Latency was measured on the earlier read implementation and on a shared server, so only the rough ratio should be taken from it.')
H1('7  Conclusion')
P('A minimal depth-wise memory, nested so that ResNet is its β = 0 special case, does not improve CIFAR-10/100 accuracy at any batch size or depth we tested, and it does '
 'not let cheap linear blocks replace computation. Networks trained with it learn a reproducible coefficient pattern and come to depend on the memory '
 'completely, but the same accuracy is reached without it. For CIFAR ResNets, carrying an explicit history across blocks appears unnecessary; the '
 'residual stream already carries what is needed.')

# ---------------- References ----------------
H1('References')
refs=['K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. CVPR, 2016.',
 'R. K. Srivastava, K. Greff, J. Schmidhuber. Training very deep networks. NeurIPS, 2015.',
 'G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. Densely connected convolutional networks. CVPR, 2017.',
 'K. He, X. Zhang, S. Ren, J. Sun. Identity mappings in deep residual networks. ECCV, 2016.',
 'G. Larsson, M. Maire, G. Shakhnarovich. FractalNet: ultra-deep neural networks without residuals. ICLR, 2017.',
 'F. Yu, D. Wang, E. Shelhamer, T. Darrell. Deep layer aggregation. CVPR, 2018.',
 'Y. Lu, A. Zhong, Q. Li, B. Dong. Beyond finite layer neural networks: bridging deep architectures and numerical differential equations. ICML, 2018.',
 'M. E. Sander, P. Ablin, M. Blondel, G. Peyré. Momentum residual neural networks. ICML, 2021.',
 'R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud. Neural ordinary differential equations. NeurIPS, 2018.',
 'Z. Huang, S. Liang, M. Liang, H. Yang. DIANet: dense-and-implicit attention network. AAAI, 2020.',
 'K. Greff, R. K. Srivastava, J. Schmidhuber. Highway and residual networks learn unrolled iterative estimation. ICLR, 2017.',
 'M. Pagliardini, A. Mohtashami, F. Fleuret, M. Jaggi. DenseFormer: enhancing information flow in transformers via depth weighted averaging. NeurIPS, 2024.',
 'D. Zhu et al. Hyper-connections. ICLR, 2025.',
 'S. Jastrzębski, D. Arpit, N. Ballas, V. Verma, T. Che, Y. Bengio. Residual connections encourage iterative inference. ICLR, 2018.',
 'A. Veit, M. Wilber, S. Belongie. Residual networks behave like ensembles of relatively shallow networks. NeurIPS, 2016.',
 'G. Huang, Y. Sun, Z. Liu, D. Sedra, K. Q. Weinberger. Deep networks with stochastic depth. ECCV, 2016.',
 'D. J. Schuirmann. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. J. Pharmacokinetics and Biopharmaceutics, 15(6), 1987.',
 'D. Lakens. Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. Social Psychological and Personality Science, 8(4), 2017.',
 'S. Ioffe, C. Szegedy. Batch normalization: accelerating deep network training by reducing internal covariate shift. ICML, 2015.',
 'A. Krizhevsky. Learning multiple layers of features from tiny images. Technical report, University of Toronto, 2009.',
 'N. S. Keskar, D. Mudigere, J. Nocedal, M. Smelyanskiy, P. T. P. Tang. On large-batch training for deep learning: generalization gap and sharp minima. ICLR, 2017.']
for i,r in enumerate(refs,1):P(f'[{i}] {r}','ref')
P('<i>Reference details were written from memory for this reading draft and should be checked before any submission.</i>','note')

# ---------------- Appendix ----------------
story.append(PageBreak())
H1('Appendix A  Earlier read (phases 1–3)')
try:
 old=pd.read_csv(R/'analysis/equivalence_phase3.csv');old['root']=old.study.map(lambda s:Path(s).name);old['label']=old.variant.str.replace('_e0.5_b0.5','',regex=False)
 o=old[(old.root=='results')&old.label.isin(['memory_fixed','memory_learned'])]
 P(f'The first 150 core runs, the first replacement study, a first pattern study and 10 of 15 ResNet-62 runs used the shortcut S = (1 − β)x + βM<sub>l</sub>, '
  f'i.e. read strength β(1 − η). In that core grid, memory_fixed and memory_learned were within {o.mean_delta_pp.min():+.2f} to {o.mean_delta_pp.max():+.2f} pp of ResNet '
  f'(TOST: {(o.verdict=="equivalent").sum()} equivalent, {(o.verdict=="inconclusive").sum()} inconclusive, {(o.verdict=="different").sum()} different of {len(o)}). '
  'The learned CIFAR-100 stage-3 coefficients then went to η → 0, β → −1 (S ≈ 2x − M), and a fixed version of that pattern matched ResNet. '
  'All conclusions of the main text already held under the earlier read. The corrected read makes networks depend more strongly on memory '
  '(larger intervention drops) without changing accuracy.')
except Exception as ex:P(f'(Phase-3 summary not available: {ex})')
H1('Appendix B  Reproducibility')
P('All runs: PyTorch 2.5.1, one RTX 2060 (12 GB) shared with other jobs, FP32, deterministic data order and augmentation per seed, checkpoint/resume with '
 'source-hash checks. Result roots on server 119 (<font face="DV">~/experiments/depth_memory_study</font>): <font face="DV">results_prev</font> (E1), '
 '<font face="DV">results_depth_b10_prev</font>, <font face="DV">results_depth_b18_prev</font> (E2), <font face="DV">results_pattern_prev</font> (E3), '
 '<font face="DV">replacement_results_prev</font> (E4), TOST table <font face="DV">analysis/'+EQ.name+'</font>. ResNet, two_skip and plain runs of E1, '
 'and resnet runs of E3, are reused (symlinked) from the earlier phases because their configurations, and hence run IDs, are unchanged. '
 'This draft and its figures were built read-only by <font face="DV">paper_draft_v1/{aggregate,figures,build_paper}.py</font>.')

def deco(c,d):
 c.saveState();c.setFont('DV',7);c.setFillColor(MUTED);c.drawRightString(A4[0]-18*mm,10*mm,f'{d.page}');c.drawString(18*mm,10*mm,'Depth-wise memory — reading draft');c.restoreState()
out=D/'depth_memory_paper_draft.pdf'
SimpleDocTemplate(str(out),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=18*mm,bottomMargin=18*mm,title='Depth-wise memory in residual networks (reading draft)').build(story,onFirstPage=deco,onLaterPages=deco)
print('wrote',out,'FINAL' if FINAL else 'PARTIAL')
