#!/usr/bin/env python3
"""Build the phase 1-2 results + phase 3 plan PDF. Reads finished summaries only; never trains."""
import glob,os,sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(sys.argv[1] if len(sys.argv)>1 else '.')
OUT=ROOT/'analysis/report';OUT.mkdir(parents=True,exist_ok=True)
FONTS=Path(matplotlib.get_data_path())/'fonts/ttf'
pdfmetrics.registerFont(TTFont('DV',str(FONTS/'DejaVuSans.ttf')));pdfmetrics.registerFont(TTFont('DVB',str(FONTS/'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFont(TTFont('DVI',str(FONTS/'DejaVuSans-Oblique.ttf')));pdfmetrics.registerFont(TTFont('DVM',str(FONTS/'DejaVuSansMono.ttf')))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily('DV',normal='DV',bold='DVB',italic='DVI',boldItalic='DVB')

INK='#1f2933';MUTED='#52606d';ACCENT='#2f6f9f';RULE='#d9e2ec'
C={'resnet':'#52606d','memory_fixed':'#2f6f9f','memory_learned':'#c05621','two_skip':'#2f855a','plain':'#9b2c2c',
   'linear_plain':'#52606d','linear_fixed':'#2f6f9f','linear_learned':'#c05621','memory_only':'#2f855a'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.edgecolor':'#9aa5b1','axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e7eb','grid.linewidth':.6,'legend.frameon':False})

# ---------- data ----------
core=pd.read_csv(ROOT/'results/summary/groups.csv')
pv=pd.read_csv(ROOT/'results/summary/paired_vs_resnet.csv')
eq=pd.read_csv(ROOT/'analysis/equivalence_existing.csv')
rg=pd.read_csv(ROOT/'replacement_results/summary/groups.csv')
rp=pd.read_csv(ROOT/'replacement_results/summary/paired_accuracy.csv')
cg=pd.read_csv(ROOT/'replacement_results/summary/cost_accuracy_groups.csv')
coef=[];traj=[];eff=[]
for run in glob.glob(str(ROOT/'results/runs/*_memory_learned_b128_s*')):
 ds=Path(run).name.split('_')[0]
 d=pd.read_csv(f'{run}/selected/diagnostics/coefficients.csv');d['dataset']=ds;coef.append(d)
 for ep in sorted(glob.glob(f'{run}/epochs/*/coefficients.csv')):
  t=pd.read_csv(ep);t['epoch']=int(Path(ep).parent.name);t['dataset']=ds;traj.append(t)
for f in glob.glob(str(ROOT/'results/runs/*_memory_*_b128_s*/selected/interventions/effects.csv')):
 n=Path(f).parts[-4].split('_');d=pd.read_csv(f);d['dataset']=n[0];d['method']='memory_'+n[2];eff.append(d)
coef=pd.concat(coef);traj=pd.concat(traj);eff=pd.concat(eff)
coef['q']=coef.beta*(1-coef.eta)

def save(fig,name):
 p=OUT/f'{name}.png';fig.savefig(p,dpi=220,bbox_inches='tight');plt.close(fig);return p

# Fig 1: paired deltas vs resnet, 90% CI, margin band
def fig_core():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
 methods=['memory_fixed_e0.5_b0.5','memory_learned','two_skip'];labels={'memory_fixed_e0.5_b0.5':'memory_fixed','memory_learned':'memory_learned','two_skip':'two_skip'}
 for ax,ds in zip(axes,['cifar10','cifar100']):
  ax.axhspan(-.5,.5,color='#e6f0f7',zorder=0);ax.axhline(0,color='#9aa5b1',lw=.8)
  for j,m in enumerate(methods):
   s=eq[(eq.study=='results')&(eq.dataset==ds)&(eq.variant==m)].sort_values('batch_size')
   x=[i+(j-1)*.18 for i in range(len(s))];col=C[labels[m]]
   ax.errorbar(x,s.mean_delta_pp,yerr=[s.mean_delta_pp-s.ci_low_pp,s.ci_high_pp-s.mean_delta_pp],fmt='o',ms=4,color=col,capsize=2,lw=1,label=labels[m])
  ax.set_xticks(range(3));ax.set_xticklabels(['batch 16','batch 32','batch 128']);ax.set_title(ds.upper().replace('CIFAR','CIFAR-'),fontsize=9,color=INK);ax.set_ylim(-1.2,1.0)
 axes[0].set_ylabel('Δ test acc. vs ResNet (pp)\nmean, 90% CI, 5 paired seeds');axes[1].legend(loc='lower right',fontsize=7.5)
 axes[0].text(.02,.94,'shaded: ±0.5pp equivalence margin',transform=axes[0].transAxes,fontsize=7,color=MUTED)
 return save(fig,'fig_core_delta')

def fig_coef():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.7),sharey=True)
 for ax,ds in zip(axes,['cifar10','cifar100']):
  g=coef[coef.dataset==ds].groupby('block');blocks=sorted(coef.block.unique());x=range(len(blocks))
  for key,col,lab in [('beta','#c05621','β (read strength)'),('eta','#2f6f9f','η (write rate)')]:
   m=g[key].mean().reindex(blocks);s=g[key].std().reindex(blocks)
   ax.errorbar([i+(.12 if key=='eta' else -.12) for i in x],m,yerr=s,fmt='o',ms=3.5,color=col,capsize=2,lw=1,label=lab)
  for b in [3.5,7.5]:ax.axvline(b,color='#cbd2d9',lw=.8,ls='--')
  ax.axhline(0,color='#9aa5b1',lw=.8);ax.set_xticks(list(x));ax.set_xticklabels(blocks,fontsize=7);ax.set_xlabel('eligible block (stage 1 | stage 2 | stage 3)')
  ax.set_title(ds.upper().replace('CIFAR','CIFAR-'),fontsize=9,color=INK);ax.set_ylim(-1.1,1.1)
 axes[0].set_ylabel('selected-checkpoint value\nmean ± SD over 5 seeds');fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,-.08))
 return save(fig,'fig_coefficients')

def fig_traj():
 fig,ax=plt.subplots(figsize=(7.2,2.5))
 t=traj[traj.dataset=='cifar100'].groupby(['epoch','block']).beta.mean().unstack()
 cols={4:'#2f855a',6:'#9b2c2c',11:'#c05621',12:'#d69e2e',13:'#2f6f9f',14:'#1f2933'}
 for b,col in cols.items():ax.plot(t.index,t[b],color=col,lw=1.4,label=f'block {b}')
 ax.axhline(0,color='#9aa5b1',lw=.8);ax.set_xlabel('training epoch');ax.set_ylabel('learned β (seed mean)');ax.set_ylim(-1.05,1.05)
 ax.legend(ncol=6,fontsize=7,loc='upper center',bbox_to_anchor=(.5,1.17));ax.set_xscale('log');ax.set_xticks([1,2,5,10,20,50,100]);ax.set_xticklabels([1,2,5,10,20,50,100])
 return save(fig,'fig_trajectory')

def fig_interv():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),sharey=True)
 kinds=['bypass_read','reset','freeze_write','shuffle'];kc=['#52606d','#2f6f9f','#c05621','#9b2c2c']
 for ax,ds in zip(axes,['cifar10','cifar100']):
  for j,(m,lab) in enumerate([('memory_fixed','fixed'),('memory_learned','learned')]):
   for k,(kind,col) in enumerate(zip(kinds,kc)):
    v=eff[(eff.dataset==ds)&(eff.method==m)&(eff.kind==kind)&(eff.block==-1)].delta_accuracy_pp.mean()
    ax.bar(j*5+k,v,color=col,width=.85,label=kind if (j==0 and ds=='cifar10') else None)
  ax.set_xticks([1.5,6.5]);ax.set_xticklabels(['memory_fixed','memory_learned']);ax.set_title(ds.upper().replace('CIFAR','CIFAR-')+': intervention at all blocks',fontsize=9,color=INK)
 axes[0].set_ylabel('Δ validation acc. (pp)');fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,-.06))
 return save(fig,'fig_interventions')

def fig_repl():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),sharey=False)
 for ax,ds in zip(axes,['cifar10','cifar100']):
  full=rg[(rg.dataset==ds)&(rg.fraction==0)]
  for v in ['linear_plain','linear_fixed','linear_learned','memory_only']:
   s=rg[(rg.dataset==ds)&(rg.variant==v)].sort_values('fraction')
   ctrl={'linear_plain':'full_plain','linear_fixed':'full_fixed','linear_learned':'full_learned','memory_only':'full_learned'}[v]
   f0=full[full.variant==ctrl].iloc[0]
   xs=[0]+list(s.fraction*100);ys=[f0.test_accuracy_mean]+list(s.test_accuracy_mean);es=[f0.test_accuracy_sample_sd]+list(s.test_accuracy_sample_sd)
   off={'linear_plain':-1.5,'linear_fixed':-.5,'linear_learned':.5,'memory_only':1.5}[v]
   ax.errorbar([x+off for x in xs],ys,yerr=es,fmt='-o',ms=3.5,lw=1,capsize=2,color=C[v],label=v)
  ax.set_xticks([0,25,50]);ax.set_xticklabels(['0% (full)','25%','50%']);ax.set_xlabel('fraction of eligible blocks replaced');ax.set_title(ds.upper().replace('CIFAR','CIFAR-'),fontsize=9,color=INK)
 axes[0].set_ylabel('test accuracy (%), mean ± SD');axes[1].legend(fontsize=7)
 return save(fig,'fig_replacements')

figs=dict(core=fig_core(),coef=fig_coef(),traj=fig_traj(),interv=fig_interv(),repl=fig_repl())

# ---------- document ----------
ss=getSampleStyleSheet()
H1=ParagraphStyle('H1',parent=ss['Heading1'],keepWithNext=1,fontName='DVB',fontSize=14,leading=18,textColor=INK,spaceBefore=10,spaceAfter=6)
H2=ParagraphStyle('H2',parent=ss['Heading2'],keepWithNext=1,fontName='DVB',fontSize=11,leading=14,textColor=ACCENT,spaceBefore=8,spaceAfter=4)
B=ParagraphStyle('B',parent=ss['BodyText'],fontName='DV',fontSize=9,leading=13,textColor=INK,spaceAfter=5)
SM=ParagraphStyle('SM',parent=B,fontSize=7.8,leading=10.5,textColor=MUTED)
BL=ParagraphStyle('BL',parent=B,leftIndent=12,bulletIndent=2,spaceAfter=3)
CODE=ParagraphStyle('CODE',parent=B,fontName='DVM',fontSize=8.2,leading=11,backColor='#f5f7fa',borderPadding=5,leftIndent=4,rightIndent=4,spaceBefore=3,spaceAfter=8)
TC=ParagraphStyle('TC',parent=B,fontSize=7.6,leading=9.5,spaceAfter=0)
TH=ParagraphStyle('TH',parent=TC,fontName='DVB',textColor=colors.white)

def P(t,s=B):return Paragraph(t,s)
def bullets(items):return [Paragraph(i,BL,bulletText='•') for i in items]
def img(p,w=170):
 from PIL import Image as PI
 W,H=PI.open(p).size;return Image(str(p),width=w*mm,height=w*mm*H/W)
def table(rows,widths,hl=None):
 data=[[Paragraph(str(c),TH) for c in rows[0]]]+[[Paragraph(str(c),TC) for c in r] for r in rows[1:]]
 t=Table(data,colWidths=[w*mm for w in widths],repeatRows=1)
 st=[('BACKGROUND',(0,0),(-1,0),colors.HexColor(ACCENT)),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LINEBELOW',(0,1),(-1,-1),.4,colors.HexColor(RULE)),
     ('TOPPADDING',(0,0),(-1,-1),2.5),('BOTTOMPADDING',(0,0),(-1,-1),2.5),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4)]
 for i in range(1,len(data)):
  if i%2==0:st.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor('#f8fafc')))
 for (r,c,col) in (hl or []):st.append(('BACKGROUND',(c,r),(c,r),colors.HexColor(col)))
 t.setStyle(TableStyle(st));return t
def cap(t):return P(t,SM)
f2=lambda v:f'{v:.2f}';sg=lambda v:f'{v:+.2f}'

story=[]
mem=eq[(eq.study=='results')&eq.variant.str.startswith('memory')];assert len(mem)==12
MEM_EQ=int((mem.verdict=='equivalent').sum())
story+= [P('Depth-wise memory in CIFAR ResNets',ParagraphStyle('T',parent=H1,fontSize=20,leading=24,spaceAfter=2)),
 P('Results of the core and replacement studies, and the phase 3 plan now running',ParagraphStyle('ST',parent=B,fontSize=10.5,textColor=MUTED)),
 P('Server 119 (RTX 2060) · /home/jem/experiments/depth_memory_study · report generated 30 October 2026',SM),Spacer(1,8)]

story.append(P('Summary',H2))
story+=bullets([
 ('<b>No accuracy gain.</b> Across 150 core runs (5 models × 3 batch sizes × 2 datasets × 5 seeds), memory shortcuts are within ±0.3pp of a standard ResNet. Seed-to-seed SD is 0.2–0.8pp. A paired equivalence test (±0.5pp) confirms equivalence in {MEM_EQ} of 12 memory/ResNet cells. CIFAR-10 batch 32 memory_fixed is +0.31pp (90% CI +0.04 to +0.58), the only cell that differs. The rest are inconclusive because the seed spread is too wide.').replace('{MEM_EQ}',str(MEM_EQ)),
 '<b>The networks do use memory, but they do not gain from it.</b> Turning memory off at every block costs 11–48pp, and shuffling memory between images costs up to 70pp. Trained networks adapt to whatever shortcut they are given.',
 '<b>The learned coefficients converge to the same structure for every seed.</b> On CIFAR-100 the last stage goes to η→0, β→−1, so the shortcut becomes S ≈ 2x − M. That is a difference from the stage’s early representation. The pattern forms in the first 5–20 epochs.',
 '<b>Replacing blocks with linear + memory gives nothing extra.</b> Memory variants stay within ±0.3pp of linear_plain. They are about 1.9× slower at equal MACs, from unfused elementwise operations, and the GPU was shared during timing. Removing 25% / 50% of blocks costs 0.5 / 1.0pp on CIFAR-10 and 0.85 / 1.5pp on CIFAR-100.',
 '<b>Phase 3 is now running.</b> It adds equivalence tests, a linear-only replacement with no shortcut, a fresh latency benchmark, the learned pattern as a fixed design on new seeds, and depth scaling to ResNet-62 / ResNet-110.'])

story.append(Spacer(1,4))
story.append(P('1. Goal and hypothesis',H1))
story.append(P('Test whether a separate, differentiable state carried across residual blocks <i>within one image’s forward pass</i> helps classification, and whether it changes how the network uses earlier activations. Memory is not a cache across images or batches. At each eligible block, with input x, residual branch F(x) and previous memory M:'))
story.append(P('M<sub>new</sub> = (1 − η) M + η x<br/>S = (1 − β) x + β M<sub>new</sub> = x + β(1 − η)(M − x)<br/>x<sub>next</sub> = ReLU(F(x) + S)',CODE))
story+=bullets(['η is the write rate and β the read strength. With learned coefficients, η = sigmoid(·) and β = tanh(·), one scalar each per eligible block.',
 'Each stage starts with a standard ResNet block. Memory is initialised to that block’s projected input and reset at every stage, so the study tests memory <i>within</i> a resolution stage.',
 'β = 0 or η = 1 reduce exactly to ResNet, which the self-test checks. Locally only q = β(1 − η) matters for the readout, while η also shapes future memory.'])
story.append(P('Goals',H2))
story+=bullets(['G1: does memory improve test accuracy over a matched ResNet (same seeds, initialisation and schedule)?',
 'G2: if networks use memory, how? Measured with interventions (bypass read, reset, freeze write, shuffle) and learned coefficients.',
 'G3: can memory let a block be replaced by something cheaper (a linear 1×1 plus memory), and at what accuracy/latency cost?'])

story.append(P('2. Experimental design',H1))
story.append(P('Phase 1: core study (150 runs)',H2))
story.append(table([['Model','Block output','Notes'],
 ['plain','ReLU(F(x))','no shortcut; fewer params (no projections)'],
 ['resnet','ReLU(F(x) + P(x))','standard CIFAR ResNet reference'],
 ['two_skip','ReLU(F(x) + (x + x<sub>prev</sub>)/2)','fixed average of two inputs'],
 ['memory_fixed','equations above, η = β = 0.5','same parameter count as ResNet'],
 ['memory_learned','learned η, β per block; init η .5, β .1','+2 scalars per eligible block']],[30,62,78]))
story.append(Spacer(1,4))
story+=bullets(['Backbone: CIFAR ResNet-32 (5 blocks per stage, widths 16/32/64). Datasets: CIFAR-10 and CIFAR-100. Seeds 0, 4, 42, 56, 104. Training batch sizes 16, 32 and 128.',
 'SGD with momentum .9, weight decay 5e-4, LR 0.1 with a cosine schedule, 100 epochs, FP32. 45k train / 5k stratified validation. The test set is evaluated once, at the best-validation epoch.',
 'Logged per run: per-epoch metrics and coefficients, behaviour probes, gradients, and interventions on 1,024 validation images at the selected checkpoint.',
 'The planned 510-run fixed (η, β) sweep was <b>postponed</b> after the core results and is now dropped (section 5).'])
story.append(P('Phase 2: trained replacements (110 runs)',H2))
story.append(P('Starting from each batch-128 parent’s best checkpoint, 25% (blocks 5, 10, 15) or 50% (3, 5, 8, 10, 13, 15) of eligible blocks have both 3×3 convolutions and their BatchNorms removed. The rest of the network is fine-tuned for 30 epochs (LR .01 with a cosine schedule, fresh SGD). Full-network controls get the same fine-tuning budget.'))
story.append(table([['Variant','Replaced-block output','Parent'],
 ['memory_only','ReLU(S)','memory_learned'],['linear_plain','ReLU(A(x) + x)','resnet'],['linear_fixed','ReLU(A(x) + S), η = β = .5','memory_fixed'],
 ['linear_learned','ReLU(A(x) + S), learned η, β','memory_learned'],['full_plain / full_fixed / full_learned','unchanged network, same fine-tuning','resnet / fixed / learned']],[48,72,50]))
story.append(cap('A = bias-free 1×1 convolution, zero-initialised. Four variants × 2 fractions × 2 datasets × 5 seeds = 80 runs, plus 30 controls. A latency benchmark (batch 1 and 32, 100 timed passes) followed.'))

story.append(PageBreak())
story.append(P('3. Results',H1))
story.append(P('3.1 Accuracy: memory vs ResNet',H2))
rows=[['Dataset','Batch','plain','resnet','two_skip','memory_fixed','memory_learned']]
for ds in ['cifar10','cifar100']:
 for b in [16,32,128]:
  r=[ds.replace('cifar','CIFAR-'),b]
  for m in ['plain','resnet','two_skip','memory_fixed','memory_learned']:
   s=core[(core.dataset==ds)&(core.batch_size==b)&(core.method==m)].iloc[0];r.append(f'{s.test_accuracy_mean:.2f} ± {s.test_accuracy_sample_sd:.2f}')
  rows.append(r)
story.append(table(rows,[20,13,27,27,27,28,28]))
story.append(cap('Test accuracy (%), mean ± sample SD over 5 seeds. Plain collapses at small batch sizes (CIFAR-100 batch 16: 26.5 ± 9.4). Every model with a shortcut is within about 0.3pp of ResNet.'))
story.append(Spacer(1,4));story.append(img(figs['core'],165))
story.append(cap('Figure 1. Paired difference from ResNet (same seed), with 90% CI. Every interval overlaps or sits inside the ±0.5pp band.'))

story.append(P('3.2 Equivalence test (TOST, ±0.5pp, α = .05)',H2))
e1=eq[(eq.study=='results')&(eq.variant!='plain')].copy()
e1['variant']=e1.variant.str.replace('memory_fixed_e0.5_b0.5','memory_fixed')
rows=[['Dataset','Batch','Model','Δ (pp)','90% CI','Verdict']];hl=[]
vc={'equivalent':'#e3f2e8','different':'#fde8e8','inconclusive':'#fdf6e3'}
for i,(_,r) in enumerate(e1.sort_values(['dataset','batch_size','variant']).iterrows(),1):
 rows.append([r.dataset.replace('cifar','CIFAR-'),int(r.batch_size),r.variant,sg(r.mean_delta_pp),f'[{sg(r.ci_low_pp)}, {sg(r.ci_high_pp)}]',r.verdict]);hl.append((i,5,vc[r.verdict]))
story.append(table(rows,[22,14,34,18,38,26],hl))
story.append(cap('“Equivalent”: the 90% CI lies inside ±0.5pp. “Different”: the paired test finds a difference. “Inconclusive”: neither, because the seed spread is too large for n = 5. The only “different” cell is a +0.31pp gain, too small to matter in practice.'))

story.append(PageBreak())
story.append(P('3.3 Mechanism: networks depend on memory',H2))
story.append(img(figs['interv'],165))
story.append(cap('Figure 2. Validation accuracy change at the selected checkpoint when one intervention is applied at every eligible block (5 seeds, batch 128). At single blocks (early/middle/late) effects are small: under 1pp for bypass, up to 18pp for shuffle on CIFAR-100 learned.'))
rows=[['Dataset','Model','bypass_read','reset','freeze_write','shuffle']]
for ds in ['cifar10','cifar100']:
 for m in ['memory_fixed','memory_learned']:
  r=[ds.replace('cifar','CIFAR-'),m]
  for k in ['bypass_read','reset','freeze_write','shuffle']:r.append(sg(eff[(eff.dataset==ds)&(eff.method==m)&(eff.kind==k)&(eff.block==-1)].delta_accuracy_pp.mean()))
  rows.append(r)
story.append(table(rows,[22,32,28,28,28,28]))
story+=bullets(['Shuffling memory between images hurts far more than bypassing it, so each image’s own memory is being used.',
 'Since memory gives no accuracy gain over ResNet, this dependence reads as co-adaptation to the available shortcut rather than added ability.'])

story.append(P('3.4 Learned coefficients converge to a consistent structure',H2))
story.append(img(figs['coef'],165))
story.append(cap('Figure 3. Learned η and β per eligible block at the selected checkpoint (batch 128). Dashed lines separate stages.'))
story+=bullets(['<b>End of stage 1 (block 4):</b> β ≈ +0.95, η ≈ 0.2. It reads strongly from a slowly updated history (both datasets).',
 '<b>First eligible block of stages 2 and 3:</b> β ≈ −0.9. It moves away from the stage-entry projection.',
 '<b>CIFAR-100 stage 3 (blocks 12–14):</b> η → 0 and β → −1 with seed SD ≈ 0.00. Then S ≈ 2x − M with M frozen, so the block adds the <i>change since the start of the stage</i>. CIFAR-10 stage 3 is less consistent across seeds.'])
story.append(img(figs['traj'],165))
story.append(cap('Figure 4. CIFAR-100 learned β over training (seed mean). Stage-3 β starts near +0.7, turns negative around epoch 5 and reaches about −1 by epochs 20–30.'))

story.append(P('3.5 Trained replacements',H2))
story.append(img(figs['repl'],165))
story.append(cap('Figure 5. Test accuracy against the fraction of blocks replaced. Points at 0% are each variant’s full fine-tuned control.'))
rows=[['Dataset','Fraction','Variant','Test acc.','Δ vs linear_plain','Δ vs full control','TOST vs linear_plain']]
eqr=eq[(eq.study=='replacement_results')&(eq.reference=='linear_plain')]
for ds in ['cifar10','cifar100']:
 for fr in [.25,.5]:
  for v in ['linear_plain','linear_fixed','linear_learned','memory_only']:
   s=rg[(rg.dataset==ds)&(rg.fraction==fr)&(rg.variant==v)].iloc[0];p=rp[(rp.dataset==ds)&(rp.fraction==fr)&(rp.variant==v)]
   t=eqr[(eqr.dataset==ds)&(eqr.fraction.astype(float)==fr)&(eqr.variant==v)]
   rows.append([ds.replace('cifar','CIFAR-'),f'{int(fr*100)}%',v,f'{s.test_accuracy_mean:.2f} ± {s.test_accuracy_sample_sd:.2f}',
    '—' if v=='linear_plain' else sg(p.delta_vs_linear_plain_pp.mean()),sg(p.delta_vs_full_control_pp.mean()),'reference' if t.empty else t.iloc[0].verdict])
story.append(table(rows,[19,17,27,27,25,25,30]))
story.append(cap('Every replacement is significantly worse than its full control (all “different” in TOST). Against linear_plain, memory variants are equivalent or inconclusive, never better.'))
rows=[['Dataset','Variant','Fraction','MACs (M)','Params (k)','Latency b1 (ms)','Latency b32 (ms)']]
for ds in ['cifar100']:
 for v,fr in [('full_plain',0),('full_learned',0),('linear_plain',.25),('linear_plain',.5),('linear_learned',.25),('linear_learned',.5),('memory_only',.25),('memory_only',.5)]:
  s=cg[(cg.dataset==ds)&(cg.variant==v)&(cg.fraction==fr)]
  b1=s[s.inference_batch==1].iloc[0];b32=s[s.inference_batch==32].iloc[0]
  rows.append([ds.replace('cifar','CIFAR-'),v,f'{int(fr*100)}%',f'{b1.conv_linear_macs_mean/1e6:.1f}',f'{b1.parameters_mean/1e3:.0f}',f2(b1.latency_ms_median_mean),f2(b32.latency_ms_median_mean)])
story.append(table(rows,[19,28,16,20,20,30,30]))
story.append(cap('Cost on CIFAR-100; CIFAR-10 is the same apart from the classifier. Memory adds about 2.5 ms of fixed latency from unfused elementwise operations. Timings were taken on a shared GPU, and one memory_only 50% batch-32 value (4.4 ms) is inconsistent with the others, so phase 3 re-times everything.'))

story.append(P('4. Interpretation',H1))
story+=bullets(['At ResNet-32 depth, memory does not change the accuracy a CIFAR ResNet can reach. ResNet, two_skip and both memory models are equivalent within about 0.5pp.',
 'Networks still rely heavily on memory once trained with it, and they learn a seed-consistent structure: strong history reading at the end of stage 1, and “subtract the stage-entry state” in the last stage. The open question is whether this structure is <i>useful</i> or just one of many equivalent parameterisations that BatchNorm and the convolutions absorb.',
 'For replacing blocks, the plain identity shortcut is as good as memory and about twice as fast. Memory is not an efficiency gain in the current implementation.',
 'The fixed (η, β) sweep would need many more than 5 seeds to resolve differences of 0.1–0.3pp, so it was dropped in favour of targeted tests.'])

story.append(PageBreak())
story.append(P('5. Phase 3 plan (running since 30 Oct 16:03)',H1))
story.append(P('Launched as <font name="DVM">bash run_next_pipeline.sh</font> in screen on server 119. Steps run in order and each resumes after an interruption. Original scripts are backed up in <font name="DVM">backup_20261030/</font>. The core training code is unchanged.'))
story.append(table([['#','Step','Runs','Question it answers','Est. time*'],
 ['1','Equivalence tests (TOST)','CPU','Turn “not significant” into equivalent / different / inconclusive. <b>Done</b> (section 3.2).','min'],
 ['2','Linear-only replacements','20 × 30 ep','Replaced block = ReLU(A(x)), no shortcut at all. Is any shortcut needed once a block is made linear?','3–4 h'],
 ['3','Re-benchmark (tag idle)','130 ckpts','Latency for all checkpoints measured in one session. Needs an idle GPU to be meaningful.','~1 h'],
 ['4','Learned pattern, fixed','20 × 100 ep','Train the converged pattern as a fixed design on new seeds 1, 2, 3, 5, 7. Does the structure matter, or only learnability?','12–15 h'],
 ['5','Depth scaling','30 × 100 ep','ResNet-62 / ResNet-110 on CIFAR-100: resnet, memory_fixed, memory_learned. Does memory help where depth makes optimisation hard?','~2 days'],
 ['6','Final TOST','CPU','Equivalence across all new studies → analysis/equivalence_all.csv','min']],[6,34,20,92,18]))
story.append(cap('*Idle RTX 2060. Longer while another user’s job shares the GPU, which was the case at launch.'))
story.append(P('Design details',H2))
story+=bullets(['<b>Linear-only:</b> parent is the standard ResNet checkpoint. A is <i>identity</i>-initialised, because with no shortcut a zero A outputs ReLU(0) and gets no gradient. The identity start reproduces linear_plain’s starting function. It is compared with linear_plain and full_plain on the same seeds.',
 '<b>Pattern study:</b> fixed per-block (η, β) = the seed mean of the CIFAR-100 learned runs, rounded to 2 dp and recorded in each config. Variants: <i>memory_pattern</i> (all blocks) and <i>memory_pattern_stage3</i> (last stage only; elsewhere β = 0, which matches ResNet exactly), plus fresh resnet and memory_learned controls on the same new seeds.',
 '<b>Ramp:</b> applied from the start, the pattern collapsed to chance accuracy in a smoke test. S ≈ 2x − M doubles activation RMS at every last-stage block (RMS 10 vs 2 for ResNet at initialisation). The coefficients therefore ramp linearly from the learned initialisation (η .5, β .1) to the pattern over 20 epochs, matching Figure 4, and then stay fixed. An 8-epoch check with this ramp trained normally (validation 9% → 50%).',
 '<b>Depth:</b> unchanged core protocol (LR .1 with a cosine schedule, batch 128, 100 epochs), with blocks_per_stage = 10 and 18 in separate result folders. Interventions and coefficient logs are kept for the mechanism comparison.'])
story.append(P('How the outcomes will be read',H2))
story.append(table([['Result','Interpretation','Next action'],
 ['Depth: memory ≥ +0.5pp over ResNet, TOST “different”','Memory helps where depth makes optimisation hard','Confirm on CIFAR-10 with more seeds; examine gradient flow'],
 ['Depth: still equivalent','The accuracy hypothesis is not supported at any depth tested','Write up as a null result plus the mechanism'],
 ['memory_pattern ≈ memory_learned > resnet','The structure, not learnability, carries the effect','Simplify to a fixed “stage-difference” shortcut'],
 ['memory_pattern ≈ resnet','The pattern is a reparameterisation the network absorbs','Report as mechanism only'],
 ['linear_only ≪ linear_plain','The shortcut keeps linearised blocks usable; its type barely matters','Close the replacement line'],
 ['Idle latency still ~1.9× for memory','The overhead is real in this implementation','Only revisit with a fused kernel if accuracy gains appear']],[58,62,50]))
story.append(Spacer(1,6))
story.append(P('Dropped: the 510-run fixed (η, β) sweep, and further efficiency work unless an accuracy benefit appears.',SM))

def footer(c,d):
 c.saveState();c.setFont('DV',7);c.setFillColor(colors.HexColor(MUTED))
 c.drawString(18*mm,10*mm,'Depth-wise memory study · server 119');c.drawRightString(A4[0]-18*mm,10*mm,f'{d.page}');c.restoreState()
doc=SimpleDocTemplate(str(OUT/'depth_memory_report.pdf'),pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,topMargin=16*mm,bottomMargin=16*mm,title='Depth-wise memory study: results and phase 3 plan',author='jem')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print('PDF',OUT/'depth_memory_report.pdf')
