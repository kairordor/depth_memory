#!/usr/bin/env python3
"""Build the full report (phases 1-4) PDF. Reads finished summaries only; never trains."""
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
eq=pd.read_csv(ROOT/'analysis/equivalence_phase3.csv')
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


# ---------- phase 3 / phase 4 data ----------
ci=pd.read_csv(ROOT/'replacement_results/summary/idle/cost_accuracy_groups.csv')
pg=pd.read_csv(ROOT/'results_pattern/summary/runs.csv')
dg=pd.read_csv(ROOT/'results_depth_b10/summary/runs.csv')
old=pd.read_csv(ROOT/'results/summary/runs.csv');new=pd.read_csv(ROOT/'results_prev/summary/runs.csv')
eqp=pd.read_csv(ROOT/'analysis/equivalence_prev_partial.csv')
K=['dataset','method','batch_size','seed']
on=new[new.method.str.startswith('memory')].merge(old,on=K,suffixes=('_prev','_upd'));on['d']=on.test_accuracy_prev-on.test_accuracy_upd
def coefs(root,pat):
 out=[]
 for r in glob.glob(str(ROOT/root/'runs'/pat)):
  f=Path(r)/'selected/diagnostics/coefficients.csv'
  if f.exists():d=pd.read_csv(f);d['run']=Path(r).name;out.append(d)
 return pd.concat(out)
def effects(root,pat):
 out=[]
 for f in glob.glob(str(ROOT/root/'runs'/pat/'selected/interventions/effects.csv')):d=pd.read_csv(f);d['run']=Path(f).parts[-4];out.append(d)
 return pd.concat(out)
pat_learned=coefs('results_pattern','cifar100_memory_learned_b128_s*')
def paired(a,b,key='seed'):
 # mean paired delta and 90% CI (t), a-b over shared seeds
 import math
 from scipy import stats
 m=a.merge(b,on=key);d=m.test_accuracy_x-m.test_accuracy_y;n=len(d);se=d.std()/math.sqrt(n)
 return d.mean(),d.mean()-stats.t(n-1).ppf(.95)*se,d.mean()+stats.t(n-1).ppf(.95)*se,n

def fig_pattern():
 fig,ax=plt.subplots(figsize=(7.2,2.4))
 ms=['resnet','memory_learned','memory_pattern','memory_pattern_stage3'];cols=['#52606d','#c05621','#2f6f9f','#2f855a']
 for i,(m,col) in enumerate(zip(ms,cols)):
  v=pg[pg.method==m].test_accuracy;ax.scatter([i]*len(v),v,color=col,s=14,alpha=.6,zorder=3);ax.errorbar(i+.18,v.mean(),yerr=v.std(),fmt='o',color=col,ms=5,capsize=3)
 ax.set_xticks(range(4));ax.set_xticklabels(ms);ax.set_ylabel('CIFAR-100 test acc. (%)\nseeds 1,2,3,5,7')
 return save(fig,'fig_pattern')

def fig_prev_coef():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True)
 for ax,b in zip(axes,[16,32]):
  o=coefs('results',f'cifar10_memory_learned_b{b}_s*');n=coefs('results_prev',f'cifar10_memory_learned_b{b}_s*');o['q']=o.beta*(1-o.eta)
  blocks=sorted(o.block.unique());x=list(range(len(blocks)))
  for d,key,col,lab,off in [(o,'q','#9aa5b1','old: effective read β(1−η) on M_l−1',-.15),(n,'beta','#c05621','new: β (reads M_l−1)',.0),(n,'eta','#2f6f9f','new: η',.15)]:
   g=d.groupby('block')[key];ax.errorbar([i+off for i in x],g.mean().reindex(blocks),yerr=g.std().reindex(blocks),fmt='o',ms=3.5,capsize=2,lw=1,color=col,label=lab)
  for s in [3.5,7.5]:ax.axvline(s,color='#cbd2d9',lw=.8,ls='--')
  ax.axhline(0,color='#9aa5b1',lw=.8);ax.set_xticks(x);ax.set_xticklabels(blocks,fontsize=7);ax.set_xlabel('eligible block (stage 1 | 2 | 3)');ax.set_title(f'CIFAR-10, batch {b}',fontsize=9,color=INK);ax.set_ylim(-1.1,1.1)
 axes[0].set_ylabel('selected-checkpoint value\nmean ± SD over seeds');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.1))
 return save(fig,'fig_prev_coefficients')
figs.update(pattern=fig_pattern(),prevcoef=fig_prev_coef())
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
DS=lambda d:d.replace('cifar','CIFAR-')
vc={'equivalent':'#e3f2e8','different':'#fde8e8','inconclusive':'#fdf6e3'}
mem=eq[(eq.study=='results')&eq.variant.str.startswith('memory')];assert len(mem)==12
MEM_EQ=int((mem.verdict=='equivalent').sum())
NEW_DONE=len(new[new.method.str.startswith('memory')]);PREV_N=len(on)
pm={m:pg[pg.method==m][['seed','test_accuracy']] for m in pg.method.unique()}
pl=paired(pm['memory_pattern'],pm['memory_learned'])
lat=lambda v,fr,b:ci[(ci.dataset=='cifar100')&(ci.variant==v)&(ci.fraction==fr)&(ci.inference_batch==b)].iloc[0]
RATIO=lat('full_fixed',0,1).latency_ms_median_mean/lat('full_plain',0,1).latency_ms_median_mean

story+=[P('Depth-wise memory in CIFAR ResNets',ParagraphStyle('T',parent=H1,fontSize=20,leading=24,spaceAfter=2)),
 P('Full report: experiments, results and analysis (phases 1–4)',ParagraphStyle('ST',parent=B,fontSize=10.5,textColor=MUTED)),
 P('Server 119 (RTX 2060) · /home/jem/experiments/depth_memory_study · report generated 30 November 2026',SM),Spacer(1,8)]

story.append(P('Summary',H2))
story+=bullets([
 f'<b>No accuracy gain at ResNet-32.</b> In 150 core runs, memory shortcuts are within ±0.3pp of a standard ResNet. The equivalence test (±0.5pp) confirms equivalence in {MEM_EQ} of 12 memory/ResNet cells; one is a +0.31pp difference and the rest are inconclusive at 5 seeds.',
 '<b>Trained networks depend on memory but do not gain from it.</b> At batch 128, bypassing memory at every block costs 11–48pp and shuffling it between images up to 70pp. This is co-adaptation to the shortcut, not added ability.',
 '<b>The learned structure is real and reproducible.</b> CIFAR-100 stage 3 converges to η→0, β→−1 (S ≈ 2x − M) on the original seeds and again on 5 new seeds. Training that pattern as a fixed design gives the same accuracy as ResNet (equivalent, +0.14pp).',
 f'<b>For replacing blocks, any identity path is enough.</b> A linear block with no shortcut at all (linear_only) is equivalent to linear + identity in 3 of 4 cells; memory variants are no better. Measured on an idle GPU, memory blocks are {RATIO:.1f}× slower at batch 1 for the same MACs.',
 '<b>Depth (ResNet-62) shows no gain so far,</b> with 3–4 seeds per model done before the study was stopped.',
 f'<b>The shortcut read the wrong memory.</b> All runs up to Nov 25 read the updated memory M<sub>l</sub> instead of M<sub>l−1</sub>. This equals the intended model with read strength β(1−η), so the conclusions above stand as a reparameterised model, but memory_fixed actually read at 0.25. The M<sub>l−1</sub> rerun has finished {NEW_DONE} of 60 core memory runs (CIFAR-10, batch 16/32): accuracy unchanged, memory dependence stronger, and stage 3 learns a new pattern, a skip from the previous block’s input.',
 '<b>The rerun is stopped.</b> It crashed on 28 Nov when the disk filled up. Space is free again and it resumes safely (section 7).'])

story.append(P('Timeline',H2))
story.append(table([['Phase','Dates','What ran','State'],
 ['1  Core study','Oct','150 runs: 5 models × 3 batch sizes × 2 datasets × 5 seeds, 100 epochs','done'],
 ['2  Replacements','Oct','110 fine-tuning runs (25% / 50% of blocks replaced) + latency benchmark','done'],
 ['3  Follow-ups','30 Oct – 25 Nov','TOST; linear_only (20); idle re-benchmark; learned pattern as fixed design (20); depth ResNet-62','done except depth (10 / 15); stopped on purpose'],
 ['4  M<sub>l−1</sub> rerun','25 Nov –',f'60 core memory runs, then replacements, pattern, depth with the corrected read',f'{NEW_DONE} / 60 core runs; crashed 28 Nov (disk full)']],[32,26,82,36]))

story.append(P('1. Goal and model',H1))
story.append(P('Test whether a separate, differentiable state carried across residual blocks <i>within one image’s forward pass</i> helps classification, and how networks use it. Memory is per image and is reset at each resolution stage, initialised to the stage-entry block’s projected input. At eligible block l with input x<sub>l</sub> and residual branch F:'))
story.append(P('M<sub>l</sub> = (1 − η<sub>l</sub>) M<sub>l−1</sub> + η<sub>l</sub> x<sub>l</sub>          (write)<br/>S<sub>l</sub> = (1 − β<sub>l</sub>) x<sub>l</sub> + β<sub>l</sub> M<sub>l−1</sub>          (read, intended)<br/>x<sub>l+1</sub> = ReLU(F(x<sub>l</sub>) + S<sub>l</sub>)',CODE))
story+=bullets(['η is the write rate, β the read strength. Learned: η = sigmoid(·), β = tanh(·), one scalar each per eligible block. Fixed: η = β = 0.5.',
 '<b>The correction.</b> Until 25 Nov the code read the <i>updated</i> memory: S<sub>l</sub> = (1 − β)x + βM<sub>l</sub> = x + β(1 − η)(M<sub>l−1</sub> − x). That is the intended model with effective read strength q = β(1 − η). The function family of memory_learned is unchanged (q still spans (−1, 1)), but η is coupled into the read, and memory_fixed (0.5, 0.5) read at q = 0.25.',
 'A self-test now checks that the old code at β/(1 − η) gives exactly the new code’s output, and that with the intended read only β = 0 reduces to ResNet (η = 1 no longer does).'])
story.append(P('Goals',H2))
story+=bullets(['G1: does memory improve test accuracy over a matched ResNet (same seeds, initialisation, schedule)?',
 'G2: if networks use memory, how? Interventions and learned coefficients.',
 'G3: can memory make a block cheaper to replace (linear 1×1 + memory), and at what accuracy and latency?',
 'G4 (phase 3): is the learned structure itself useful, and does memory help deeper networks?'])

story.append(P('2. Experimental design',H1))
story.append(table([['Model','Block output','Notes'],
 ['plain','ReLU(F(x))','no shortcut; no projections'],['resnet','ReLU(F(x) + P(x))','reference'],
 ['two_skip','ReLU(F(x) + (x + x<sub>prev</sub>)/2)','fixed average of two inputs'],
 ['memory_fixed','equations above, η = β = 0.5','same parameters as ResNet'],['memory_learned','learned η, β; init η .5, β .1','+2 scalars per eligible block']],[30,62,78]))
story.append(Spacer(1,4))
story+=bullets(['CIFAR ResNet-32 (5 blocks per stage, widths 16/32/64); CIFAR-10 and CIFAR-100; seeds 0, 4, 42, 56, 104; training batch 16, 32, 128.',
 'SGD (momentum .9, weight decay 5e-4), LR 0.1 cosine, 100 epochs, FP32. 45k train / 5k stratified validation; test evaluated once at the best-validation epoch.',
 'Per run: per-epoch metrics and coefficients, behaviour and gradient probes, and interventions on 1,024 validation images at the selected checkpoint (bypass read, reset, freeze write, shuffle across images).',
 'Equivalence: paired TOST on seeds, margin ±0.5pp, α = .05 (90% CI). “Equivalent” = CI inside the margin; “different” = paired test significant; otherwise “inconclusive”.'])
story.append(P('Replacements (phase 2, plus linear_only in phase 3)',H2))
story.append(P('From each batch-128 parent’s best checkpoint, 25% (blocks 5, 10, 15) or 50% (3, 5, 8, 10, 13, 15) of eligible blocks lose both 3×3 convolutions. The network is fine-tuned 30 epochs (LR .01 cosine). Full-network controls get the same budget.'))
story.append(table([['Variant','Replaced-block output','Parent'],
 ['memory_only','ReLU(S)','memory_learned'],['linear_plain','ReLU(A(x) + x)','resnet'],['linear_only','ReLU(A(x)), A identity-initialised','resnet'],
 ['linear_fixed','ReLU(A(x) + S), η = β = .5','memory_fixed'],['linear_learned','ReLU(A(x) + S), learned','memory_learned'],
 ['full_plain / _fixed / _learned','unchanged network, same fine-tuning','resnet / fixed / learned']],[48,72,50]))
story.append(cap('A = bias-free 1×1 convolution, zero-initialised except in linear_only (with no shortcut, A = 0 gives no output and no gradient).'))
story.append(P('Phase 3 and 4 additions',H2))
story+=bullets(['<b>Pattern study:</b> per-block (η, β) fixed to the seed mean of the CIFAR-100 learned runs, trained from scratch on new seeds 1, 2, 3, 5, 7, with fresh resnet and memory_learned controls. memory_pattern_stage3 uses the pattern in stage 3 only. Coefficients ramp linearly from (.5, .1) over 20 epochs; without the ramp, S ≈ 2x − M doubles activations per block and training stays at chance.',
 '<b>Depth:</b> unchanged protocol at blocks_per_stage = 10 (ResNet-62) and 18 (ResNet-110), CIFAR-100, batch 128.',
 '<b>Idle re-benchmark:</b> all 130 replacement checkpoints timed again in one session (batch 1 and 32, 100 passes).',
 '<b>Phase 4:</b> <font name="DVM">--memory-read previous</font> adds the intended read. Non-memory runs keep their run IDs and are reused (90 core, 50 replacement), so only memory runs are retrained, in new <font name="DVM">*_prev</font> folders. Old results are untouched.'])

story.append(PageBreak())
story.append(P('3. Results: core and replacements (phases 1–2, updated read)',H1))
story.append(P('3.1 Accuracy',H2))
rows=[['Dataset','Batch','plain','resnet','two_skip','memory_fixed','memory_learned']]
for ds in ['cifar10','cifar100']:
 for b in [16,32,128]:
  r=[DS(ds),b]
  for m in ['plain','resnet','two_skip','memory_fixed','memory_learned']:
   s=core[(core.dataset==ds)&(core.batch_size==b)&(core.method==m)].iloc[0];r.append(f'{s.test_accuracy_mean:.2f} ± {s.test_accuracy_sample_sd:.2f}')
  rows.append(r)
story.append(table(rows,[20,13,27,27,27,28,28]))
story.append(cap('Test accuracy (%), mean ± SD over 5 seeds. Plain collapses at small batch; every model with a shortcut is within about 0.3pp of ResNet.'))
story.append(img(figs['core'],160))
story.append(cap('Figure 1. Paired difference from ResNet (same seed) with 90% CI; shaded band is the ±0.5pp margin.'))
story.append(P('3.2 Equivalence (TOST)',H2))
e1=eq[(eq.study=='results')&(eq.variant!='plain')].copy();e1['variant']=e1.variant.str.replace('memory_fixed_e0.5_b0.5','memory_fixed')
rows=[['Dataset','Batch','Model','Δ (pp)','90% CI','Verdict']];hl=[]
for i,(_,r) in enumerate(e1.sort_values(['dataset','batch_size','variant']).iterrows(),1):
 rows.append([DS(r.dataset),int(r.batch_size),r.variant,sg(r.mean_delta_pp),f'[{sg(r.ci_low_pp)}, {sg(r.ci_high_pp)}]',r.verdict]);hl.append((i,5,vc[r.verdict]))
story.append(table(rows,[22,14,34,18,38,26],hl))
story.append(cap('The only “different” memory cell is a +0.31pp gain (CIFAR-10, batch 32, memory_fixed), too small to matter. Inconclusive cells need more seeds, not a different conclusion.'))

story.append(P('3.3 Interventions: networks depend on memory',H2))
story.append(img(figs['interv'],160))
rows=[['Dataset','Model','bypass_read','reset','freeze_write','shuffle']]
for ds in ['cifar10','cifar100']:
 for m in ['memory_fixed','memory_learned']:
  r=[DS(ds),m]
  for k in ['bypass_read','reset','freeze_write','shuffle']:r.append(sg(eff[(eff.dataset==ds)&(eff.method==m)&(eff.kind==k)&(eff.block==-1)].delta_accuracy_pp.mean()))
  rows.append(r)
story.append(table(rows,[22,32,28,28,28,28]))
story.append(cap('Figure 2 / table: validation accuracy change (pp) with the intervention at every eligible block, batch 128, 5 seeds. Reset at every block equals bypass by construction (memory = x gives S = x). At single blocks effects are small.'))
story+=bullets(['Shuffling memory between images hurts much more than bypassing it, so each image’s own memory is used.',
 'Because accuracy does not improve, this dependence is co-adaptation: the network builds on whatever shortcut it is given.'])

story.append(P('3.4 Learned coefficients',H2))
story.append(img(figs['coef'],160))
story.append(cap('Figure 3. Learned η and β per eligible block (batch 128). Dashed lines separate stages.'))
story+=bullets(['End of stage 1 (block 4): β ≈ +0.95, η ≈ 0.2 on both datasets: a strong read of slowly updated history.',
 'First eligible block of stages 2 and 3: β ≈ −0.9, moving away from the stage-entry projection.',
 'CIFAR-100 stage 3 (blocks 12–14): η → 0, β → −1 with seed SD ≈ 0, so S ≈ 2x − M with M frozen: the block adds the change since the start of the stage.'])
story.append(img(figs['traj'],160))
story.append(cap('Figure 4. CIFAR-100 learned β over training (seed mean). Stage-3 β turns negative around epoch 5 and reaches about −1 by epochs 20–30.'))

story.append(P('3.5 Trained replacements',H2))
story.append(img(figs['repl'],160))
story.append(cap('Figure 5. Test accuracy against the fraction of blocks replaced; 0% points are the full fine-tuned controls.'))
rows=[['Dataset','Fraction','Variant','Test acc.','Δ vs linear_plain','Δ vs full control','TOST vs linear_plain']]
eqr=eq[(eq.study=='replacement_results')&(eq.reference=='linear_plain')]
for ds in ['cifar10','cifar100']:
 for fr in [.25,.5]:
  for v in ['linear_plain','linear_only','linear_fixed','linear_learned','memory_only']:
   s=rg[(rg.dataset==ds)&(rg.fraction==fr)&(rg.variant==v)].iloc[0];p=rp[(rp.dataset==ds)&(rp.fraction==fr)&(rp.variant==v)]
   t=eqr[(eqr.dataset==ds)&(eqr.fraction.astype(float)==fr)&(eqr.variant==v)]
   rows.append([DS(ds),f'{int(fr*100)}%',v,f'{s.test_accuracy_mean:.2f} ± {s.test_accuracy_sample_sd:.2f}','—' if v=='linear_plain' else sg(p.delta_vs_linear_plain_pp.mean()),sg(p.delta_vs_full_control_pp.mean()),'reference' if t.empty else t.iloc[0].verdict])
story.append(table(rows,[19,17,27,27,25,25,30]))
story.append(cap('Every replacement is significantly worse than its full control. Against linear_plain nothing is better; linear_only (no shortcut) is included here from phase 3.'))

story.append(PageBreak())
story.append(P('4. Results: phase 3 follow-ups (updated read)',H1))
story.append(P('4.1 Is a shortcut needed in a linearised block? (linear_only)',H2))
lo=eq[(eq.study=='replacement_results')&(eq.variant=='linear_only')].copy()
rows=[['Dataset','Fraction','vs','Δ (pp)','90% CI','Verdict']];hl=[]
for i,(_,r) in enumerate(lo.sort_values(['reference','dataset','fraction']).iterrows(),1):
 rows.append([DS(r.dataset),f'{int(float(r.fraction)*100)}%',r.reference,sg(r.mean_delta_pp),f'[{sg(r.ci_low_pp)}, {sg(r.ci_high_pp)}]',r.verdict]);hl.append((i,5,vc[r.verdict]))
story.append(table(rows,[22,18,30,18,38,26],hl))
story.append(cap('linear_only matches linear_plain: an identity-initialised 1×1 already carries the identity path, so an explicit shortcut, plain or memory, adds nothing once the block is linear. The cost of removal (vs full_plain) is the same as for every other variant.'))

story.append(P('4.2 Latency on an idle GPU',H2))
rows=[['Variant','Fraction','MACs (M)','Params (k)','Batch 1 (ms)','Batch 32 (ms)','Test acc.']]
for v,fr in [('full_plain',0),('full_fixed',0),('full_learned',0),('linear_plain',.25),('linear_only',.25),('linear_learned',.25),('memory_only',.25),('linear_plain',.5),('linear_only',.5),('linear_learned',.5),('memory_only',.5)]:
 b1=lat(v,fr,1);b32=lat(v,fr,32)
 rows.append([v,f'{int(fr*100)}%',f'{b1.conv_linear_macs_mean/1e6:.1f}',f'{b1.parameters_mean/1e3:.0f}',f'{b1.latency_ms_median_mean:.2f} ± {b1.latency_ms_median_sample_sd:.2f}',f'{b32.latency_ms_median_mean:.2f} ± {b32.latency_ms_median_sample_sd:.2f}',f'{b1.test_accuracy_mean:.2f}'])
story.append(table(rows,[28,16,18,18,32,32,22]))
story.append(cap(f'CIFAR-100, median latency, mean ± SD over 5 checkpoints. The memory overhead seen in phase 2 is real: full_fixed is {RATIO:.1f}× full_plain at batch 1 with identical MACs, from extra unfused elementwise operations. Replacing blocks with linear_plain or linear_only saves a little latency; memory variants stay slower than the unreplaced ResNet.'))

story.append(P('4.3 The learned pattern as a fixed design',H2))
story.append(img(figs['pattern'],160))
pe=eq[eq.study=='results_pattern']
rows=[['Model','Test acc. (mean ± SD)','Δ vs resnet','90% CI','Verdict']];hl=[]
rr=pg[pg.method=='resnet'].test_accuracy;rows.append(['resnet',f'{rr.mean():.2f} ± {rr.std():.2f}','—','',''])
for i,m in enumerate(['memory_learned','memory_pattern','memory_pattern_stage3'],2):
 v=pg[pg.method==m].test_accuracy;t=pe[pe.variant==m].iloc[0]
 rows.append([m,f'{v.mean():.2f} ± {v.std():.2f}',sg(t.mean_delta_pp),f'[{sg(t.ci_low_pp)}, {sg(t.ci_high_pp)}]',t.verdict]);hl.append((i,4,vc[t.verdict]))
story.append(table(rows,[42,36,22,38,28],hl))
story.append(cap(f'Figure 6 / table. CIFAR-100, batch 128, new seeds 1, 2, 3, 5, 7 (dots: seeds; bars: mean ± SD). memory_pattern − memory_learned = {sg(pl[0])}pp [90% CI {sg(pl[1])}, {sg(pl[2])}].'))
st3=pat_learned[pat_learned.block.isin([13,14])].groupby('block')[['eta','beta']].agg(['mean','std'])
story+=bullets([f'<b>The pattern replicates.</b> memory_learned on the new seeds converges to the same stage-3 values: block 13 η = {st3.loc[13,("eta","mean")]:.2f}, β = {st3.loc[13,("beta","mean")]:.2f}; block 14 η = {st3.loc[14,("eta","mean")]:.2f}, β = {st3.loc[14,("beta","mean")]:.2f} (seed SD ≤ 0.01).',
 '<b>The fixed pattern brings no gain.</b> memory_pattern is equivalent to ResNet. memory_learned is +0.41pp but its CI touches zero and the margin, as in phase 1 where the same comparison was equivalent. The pattern is a stable reparameterisation the network can absorb, not a better architecture.'])

story.append(P('4.4 Depth: ResNet-62 (partial)',H2))
rows=[['Model','Seeds done','Test acc. per seed','Mean']]
for m in ['resnet','memory_fixed','memory_learned']:
 s=dg[dg.method==m].sort_values('seed');rows.append([m,len(s),', '.join(f'{a:.2f} (s{b})' for a,b in zip(s.test_accuracy,s.seed)),f'{s.test_accuracy.mean():.2f}'])
story.append(table(rows,[32,20,96,22]))
de=eq[eq.study=='results_depth_b10']
story.append(cap('CIFAR-100, batch 128, updated read. Paired with ResNet: '+'; '.join(f'{r.variant.replace("_e0.5_b0.5","")} {sg(r.mean_delta_pp)}pp [{sg(r.ci_low_pp)}, {sg(r.ci_high_pp)}], n = {int(r.n)}' for _,r in de.iterrows())+'. Deeper networks gain about 2pp over ResNet-32 for every model; memory does not add to it so far. ResNet-110 never started.'))

story.append(PageBreak())
story.append(P('5. Results: the corrected read M<sub>l−1</sub> (phase 4, partial)',H1))
story.append(P(f'{NEW_DONE} of 60 core memory runs are done, all CIFAR-10: batch 16 (5 + 5 seeds) and batch 32 (4 + 4; seed 104 was interrupted). ResNet, plain and two_skip are the same runs as before.'))
story.append(P('5.1 Accuracy',H2))
rows=[['Batch','Model','Old read (M<sub>l</sub>)','New read (M<sub>l−1</sub>)','New − old, paired','New vs ResNet','TOST']];hl=[]
i=0
for b in [16,32]:
 for m in ['memory_fixed','memory_learned']:
  s=on[(on.batch_size==b)&(on.method==m)];i+=1
  t=eqp[(eqp.dataset=='cifar10')&(eqp.batch_size==b)&(eqp.variant.str.startswith(m))].iloc[0]
  rows.append([b,m,f'{s.test_accuracy_upd.mean():.2f} ± {s.test_accuracy_upd.std():.2f}',f'{s.test_accuracy_prev.mean():.2f} ± {s.test_accuracy_prev.std():.2f}',f'{sg(s.d.mean())} (n = {len(s)})',f'{sg(t.mean_delta_pp)} [{sg(t.ci_low_pp)}, {sg(t.ci_high_pp)}]',t.verdict]);hl.append((i,6,vc[t.verdict]))
story.append(table(rows,[13,28,27,27,27,36,22],hl))
story.append(cap('CIFAR-10 test accuracy (%). Old and new are paired on the same seeds; “old” is restricted to the seeds the new run has finished. Changing the read moves accuracy by at most ±0.3pp on average, within seed noise.'))

story.append(P('5.2 Learned coefficients change',H2))
story.append(img(figs['prevcoef'],160))
story.append(cap('Figure 7. CIFAR-10 memory_learned. Grey: the old runs’ effective read strength on M<sub>l−1</sub>, q = β(1 − η). Orange / blue: the new runs’ β and η.'))
story+=bullets(['<b>Sanity check passes.</b> η at the last block of each stage (4, 9, 14) stays at its initial 0.5 in the new runs: that memory write is never read, so it gets no gradient. In the old code it was read immediately and did move.',
 '<b>Stage 3 learns a skip from the previous block.</b> At blocks 12–14 the new runs go to β → +1 and η → 1 (block 13 exactly 1.00, seed SD 0.00, at both batch sizes). With η<sub>l−1</sub> = 1, M<sub>l−1</sub> = x<sub>l−1</sub>, so the block computes ReLU(F(x<sub>l</sub>) + x<sub>l−1</sub>): its shortcut skips back one block. Block 11 goes the other way (β ≈ −0.9, η ≈ 0).',
 '<b>This differs from the old CIFAR-10 runs</b>, whose stage 3 had small, seed-dependent effective reads. Because η is no longer tied into the current read, the corrected model can express “use the previous block’s input” directly, and every seed finds it. Whether CIFAR-100 keeps the old S ≈ 2x − M pattern is still open (its runs have not started).',
 'Stage 1–2 values are noisier across seeds (SD up to 1.0 at batch 32 blocks 1, 3, 7), consistent with those blocks mattering little.'])

story.append(P('5.3 Interventions',H2))
rows=[['Batch','Model','Read','bypass_read / reset','freeze_write','shuffle']]
for b in [16,32]:
 for m in ['fixed','learned']:
  for lab,root in [('old M<sub>l</sub>','results'),('new M<sub>l−1</sub>','results_prev')]:
   e=effects(root,f'cifar10_memory_{m}_b{b}_s*');g=e[e.block==-1].groupby('kind').delta_accuracy_pp.mean()
   rows.append([b,'memory_'+m,lab,sg(g['bypass_read']),sg(g['freeze_write']),sg(g['shuffle'])])
story.append(table(rows,[14,34,26,34,30,30]))
story.append(cap('CIFAR-10 validation accuracy change (pp), intervention at every eligible block, mean over finished seeds. The corrected networks depend on memory more: bypassing it costs 47–77pp instead of 19–54pp. For memory_fixed this fits the read strength doubling from 0.25 to 0.5.'))

story.append(P('6. Interpretation',H1))
story+=bullets(['<b>G1 (accuracy):</b> at ResNet-32 no memory variant beats ResNet; ResNet, two_skip and both memory models are equivalent within about 0.5pp, and the partial M<sub>l−1</sub> runs and ResNet-62 so far say the same. The accuracy hypothesis is not supported.',
 '<b>G2 (mechanism):</b> networks trained with memory rely on it heavily and learn seed-consistent structures. With the old read, CIFAR-100 stage 3 subtracts the stage-entry state; with the corrected read, CIFAR-10 stage 3 skips from the previous block. These are alternative ways to route identity information that BatchNorm and the convolutions absorb, not added capacity: a fixed version of the pattern matches ResNet exactly.',
 '<b>G3 (efficiency):</b> once a block is linear, an identity-initialised 1×1 is all that is needed. Memory gives no accuracy benefit and costs about 1.7× latency in this implementation.',
 '<b>The read bug</b> changes the parameterisation, not the accuracy conclusions so far. It does change the mechanism story, so section 3.3–3.4 and 4.3 findings should be described as results for the q = β(1 − η) model until the CIFAR-100 rerun finishes.'])

story.append(P('7. Status and what is left',H1))
story.append(table([['Step (run_prev_pipeline.sh)','Folder','Done','Left','Est. time*'],
 ['core','results_prev',f'{NEW_DONE} / 60',f'{60-NEW_DONE} memory runs (CIFAR-10 b32 s104, b128; all CIFAR-100)','3–6 days'],
 ['replacements','replacement_results_prev','50 reused','80 memory-parent runs × 30 ep','1.5–3 days'],
 ['pattern','results_pattern_prev','—','pattern re-derived from new CIFAR-100 learned runs; 15 runs','1.5–2.5 days'],
 ['depth','results_depth_b10_prev / b18_prev','4 reused','11 + 15 runs','7–12 days'],
 ['final','analysis/equivalence_prev.csv','—','TOST across all corrected studies','min']],[34,40,18,58,20]))
story.append(cap('*From the old runs’ training times. The new runs so far took 1.9× longer than the same old runs because the GPU is shared; the low end assumes an idle GPU. In total about 2–3 weeks.'))
story+=bullets(['The pipeline crashed on 28 Nov 04:46 with “No space left on device” on /mnt/hdd0. That disk is shared and now has about 100 GB free. This study is small (results_prev is 0.5 GB, about 35 MB per run), so something else filled the disk; check df -h /mnt/hdd0 before long runs.',
 'The interrupted run (memory_fixed, batch 32, seed 104) has a valid checkpoint at epoch 50 and resumes from it; the run started at the moment of the crash restarts from scratch.',
 'Resume in screen on server 119: <font name="DVM">cd /home/jem/experiments/depth_memory_study &amp;&amp; bash run_prev_pipeline.sh</font>',
 'Old roots (results, replacement_results, results_pattern, results_depth_b10) are complete and unchanged; phase 3 depth with the old read is stopped for good.'])

def footer(c,d):
 c.saveState();c.setFont('DV',7);c.setFillColor(colors.HexColor(MUTED))
 c.drawString(18*mm,10*mm,'Depth-wise memory study · full report · server 119');c.drawRightString(A4[0]-18*mm,10*mm,f'{d.page}');c.restoreState()
doc=SimpleDocTemplate(str(OUT/'depth_memory_full_report.pdf'),pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,topMargin=16*mm,bottomMargin=16*mm,title='Depth-wise memory study: full report',author='jem')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print('PDF',OUT/'depth_memory_full_report.pdf')
