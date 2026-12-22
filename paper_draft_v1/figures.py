#!/usr/bin/env python3
"""Read-only: figures + tables for the paper draft (phase 4, previous read). Writes only into paper_draft_v1/."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

R=Path(sys.argv[1] if len(sys.argv)>1 else '.');D=R/'paper_draft_v1';F=D/'figures';T=D/'tables';F.mkdir(exist_ok=True);T.mkdir(exist_ok=True)
import os
EQ=Path(os.environ['EQ_OVERRIDE']) if os.environ.get('EQ_OVERRIDE') else R/'analysis/equivalence_prev.csv'
if not EQ.exists():EQ=R/'analysis/equivalence_prev_partial.csv';print('WARNING: final TOST missing, using partial')
INK='#1f2933';MUTED='#52606d'
C={'resnet':'#52606d','memory_fixed':'#2f6f9f','memory_learned':'#c05621','two_skip':'#2f855a','plain':'#9b2c2c','memory_pattern':'#6b46c1','memory_pattern_stage3':'#b7791f',
 'linear_plain':'#52606d','linear_fixed':'#2f6f9f','linear_learned':'#c05621','memory_only':'#2f855a','linear_only':'#9b2c2c'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.edgecolor':'#9aa5b1','axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e7eb','grid.linewidth':.6,'legend.frameon':False})
DS={'cifar10':'CIFAR-10','cifar100':'CIFAR-100'}
def save(fig,name):fig.savefig(F/f'{name}.png',dpi=220,bbox_inches='tight');fig.savefig(F/f'{name}.pdf',bbox_inches='tight');plt.close(fig)

core=pd.read_csv(R/'results_prev/summary/groups.csv');core['label']=core.method
eq=pd.read_csv(EQ);eq['label']=eq.variant.str.replace('_e0.5_b0.5','',regex=False)
b10=pd.read_csv(R/'results_depth_b10_prev/summary/groups.csv');b18=pd.read_csv(R/'results_depth_b18_prev/summary/groups.csv')
pat=pd.read_csv(R/'results_pattern_prev/summary/groups.csv');rep=pd.read_csv(R/'replacement_results_prev/summary/groups.csv')
lat=pd.read_csv(R/'replacement_results/summary/idle/cost_accuracy_groups.csv')
cs=pd.read_csv(D/'data/coefficients_prev_summary.csv');es=pd.read_csv(D/'data/interventions_prev_summary.csv')

# Fig 1: schematic of one stage
def fig_schematic():
 fig,ax=plt.subplots(figsize=(7.2,2.3));ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(0,3.2)
 xs=[1.0,3.3,5.6,7.9]
 for i,x in enumerate(xs):
  ax.add_patch(FancyBboxPatch((x-.55,1.55),1.1,.8,boxstyle='round,pad=.03',fc='#e6f0f7' if i else '#eef2f5',ec='#2f6f9f' if i else MUTED,lw=1))
  ax.text(x,1.95,'entry block\n$P(x)$' if i==0 else f'block $l={i}$\n$F(x_l)$',ha='center',va='center',fontsize=7.5,color=INK)
  ax.add_patch(FancyBboxPatch((x-.45,.25),.9,.55,boxstyle='round,pad=.03',fc='#fdf2e9',ec='#c05621',lw=1))
  ax.text(x,.52,r'$M_0=P(x)$' if i==0 else f'$M_{i}$',ha='center',va='center',fontsize=7.5,color='#c05621')
  if i<3:
   ax.add_patch(FancyArrowPatch((x+.55,1.95),(xs[i+1]-.55,1.95),arrowstyle='-|>',mutation_scale=9,color=INK,lw=.9))
   ax.add_patch(FancyArrowPatch((x+.45,.52),(xs[i+1]-.45,.52),arrowstyle='-|>',mutation_scale=9,color='#c05621',lw=.9))
   ax.text((x+xs[i+1])/2,.62,r'$(1-\eta)$',ha='center',fontsize=6.5,color='#c05621')
  if i>0:
   ax.add_patch(FancyArrowPatch((x-.9,.75),(x-.25,1.55),arrowstyle='-|>',mutation_scale=8,color='#c05621',lw=.8,ls='--'))
   ax.text(x-.95,1.13,'read $\\beta$\n$(M_{l-1})$',fontsize=6.3,color='#c05621',ha='center')
   ax.add_patch(FancyArrowPatch((x+.2,1.55),(x+.2,.8),arrowstyle='-|>',mutation_scale=8,color='#2f6f9f',lw=.8))
   ax.text(x+.32,1.13,'write $\\eta$\n$(x_l)$',fontsize=6.3,color='#2f6f9f')
 ax.text(9.0,1.95,'…',fontsize=12,color=INK,va='center');ax.text(9.0,.52,'…',fontsize=12,color='#c05621',va='center')
 ax.text(5,2.85,r'$x_{l+1}=\mathrm{ReLU}\left(F(x_l)+(1-\beta_l)\,x_l+\beta_l M_{l-1}\right),\qquad M_l=(1-\eta_l)M_{l-1}+\eta_l x_l$',ha='center',fontsize=8.5,color=INK)
 save(fig,'fig1_schematic')

# Fig 2: paired delta vs resnet (core)
def fig_core():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
 methods=['memory_fixed','memory_learned','two_skip']
 for ax,ds in zip(axes,['cifar10','cifar100']):
  ax.axhspan(-.5,.5,color='#e6f0f7',zorder=0);ax.axhline(0,color='#9aa5b1',lw=.8)
  for j,m in enumerate(methods):
   s=eq[(eq.study=='results_prev')&(eq.dataset==ds)&(eq.label==m)].sort_values('batch_size')
   bi={16:0,32:1,128:2};x=[bi[b]+(j-1)*.18 for b in s.batch_size]
   ax.errorbar(x,s.mean_delta_pp,yerr=[s.mean_delta_pp-s.ci_low_pp,s.ci_high_pp-s.mean_delta_pp],fmt='o',ms=4,color=C[m],capsize=2,lw=1,label=m)
  ax.set_xticks(range(3));ax.set_xticklabels(['batch 16','batch 32','batch 128']);ax.set_title(DS[ds],fontsize=9,color=INK);ax.set_ylim(-1.3,1.3)
 axes[0].set_ylabel('Δ test accuracy vs ResNet (pp)\nmean and 90% CI, 5 paired seeds');axes[1].legend(loc='lower right',fontsize=7.5)
 axes[0].text(.02,.93,'shaded: ±0.5 pp equivalence margin',transform=axes[0].transAxes,fontsize=7,color=MUTED)
 save(fig,'fig2_core_delta')

# Fig 3: depth
def depth_table():
 rows=[]
 for depth,g in [(32,core[(core.dataset=='cifar100')&(core.batch_size==128)]),(62,b10),(110,b18)]:
  for m in ['resnet','memory_fixed','memory_learned']:
   r=g[g.method==m]
   if len(r):r=r.iloc[0];rows.append(dict(depth=depth,method=m,n=int(r.n),mean=r.test_accuracy_mean,sd=r.test_accuracy_sample_sd))
 return pd.DataFrame(rows)
def fig_depth():
 d=depth_table();fig,ax=plt.subplots(figsize=(3.6,2.7))
 for j,m in enumerate(['resnet','memory_fixed','memory_learned']):
  s=d[d.method==m];x=np.arange(len(s))+(j-1)*.1
  ax.errorbar(x,s['mean'],yerr=s['sd'],fmt='o-',ms=4,lw=1,capsize=2,color=C[m],label=m)
 ax.set_xticks(range(3));ax.set_xticklabels(['ResNet-32','ResNet-62','ResNet-110']);ax.set_ylabel('CIFAR-100 test accuracy (%)\nmean ± SD, batch 128');ax.legend(fontsize=7.5,loc='lower right')
 save(fig,'fig3_depth');return d

# Fig 4: learned coefficients
def fig_coef():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.7),sharey=True)
 for ax,ds in zip(axes,['cifar10','cifar100']):
  g=cs[(cs.study=='results_prev')&(cs.dataset==ds)&(cs.method=='memory_learned')&(cs.batch==128)].sort_values('block');x=np.arange(len(g))
  ax.errorbar(x-.12,g.beta_mean,yerr=g.beta_std,fmt='o',ms=3.5,capsize=2,lw=1,color='#c05621',label='β (read strength)')
  ax.errorbar(x+.12,g.eta_mean,yerr=g.eta_std,fmt='s',ms=3.2,capsize=2,lw=1,color='#2f6f9f',label='η (write rate)')
  for b in [3.5,7.5]:ax.axvline(b,color='#cbd2d9',lw=.8,ls='--')
  ax.axhline(0,color='#9aa5b1',lw=.8);ax.set_xticks(x);ax.set_xticklabels(g.block,fontsize=7);ax.set_xlabel('block (stage 1 | stage 2 | stage 3)');ax.set_title(DS[ds],fontsize=9,color=INK);ax.set_ylim(-1.15,1.15)
 axes[0].set_ylabel('value at selected checkpoint\nmean ± SD, 5 seeds');fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,-.1))
 save(fig,'fig4_coefficients')

# Fig 5: interventions (all blocks)
def fig_interv():
 e=es[es.block==-1].copy()
 cells=[('results_prev','cifar10',128,'ResNet-32\nCIFAR-10'),('results_prev','cifar100',128,'ResNet-32\nCIFAR-100'),('results_depth_b10_prev','cifar100',128,'ResNet-62\nCIFAR-100'),('results_depth_b18_prev','cifar100',128,'ResNet-110\nCIFAR-100')]
 kinds=[('bypass_read','bypass read (β=0)'),('freeze_write','freeze write (η=0)'),('shuffle','shuffle across images')]
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True)
 for ax,m in zip(axes,['memory_fixed','memory_learned']):
  for k,(kind,lab) in enumerate(kinds):
   v=[];s=[]
   for st,ds,b,_ in cells:
    r=e[(e.study==st)&(e.dataset==ds)&(e.batch==b)&(e.method==m)&(e.kind==kind)];v.append(r['mean'].iloc[0] if len(r) else np.nan);s.append(r['std'].iloc[0] if len(r) else 0)
   ax.bar(np.arange(4)+(k-1)*.26,v,.26,yerr=s,capsize=1.5,color=['#2f6f9f','#2f855a','#9b2c2c'][k],label=lab,error_kw=dict(lw=.7))
  ax.set_xticks(range(4));ax.set_xticklabels([c[3] for c in cells],fontsize=7);ax.set_title(m,fontsize=9,color=INK);ax.axhline(0,color='#9aa5b1',lw=.8)
 axes[0].set_ylabel('Δ accuracy (pp), all blocks\nmean ± SD, 5 seeds, batch 128');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,-.12))
 save(fig,'fig5_interventions')

# Fig 6: replacements
def fig_rep():
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.8))
 vs=['linear_plain','linear_only','linear_fixed','linear_learned','memory_only']
 for ax,ds in zip(axes,['cifar10','cifar100']):
  full=rep[(rep.dataset==ds)&(rep.fraction==0)]
  for j,v in enumerate(vs):
   s=rep[(rep.dataset==ds)&(rep.variant==v)].sort_values('fraction')
   ax.errorbar(np.arange(len(s))+(j-2)*.09,s.test_accuracy_mean,yerr=s.test_accuracy_sample_sd,fmt='o',ms=3.5,capsize=2,lw=1,color=C[v],label=v)
  ax.axhline(full[full.variant=='full_plain'].test_accuracy_mean.iloc[0],color=MUTED,ls=':',lw=1,label='full ResNet (fine-tuned)')
  ax.set_xticks([0,1]);ax.set_xticklabels(['25% replaced','50% replaced']);ax.set_xlim(-.5,1.5);ax.set_title(DS[ds],fontsize=9,color=INK)
 axes[0].set_ylabel('test accuracy (%)\nmean ± SD, 5 seeds');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,fontsize=7.2,loc='lower center',bbox_to_anchor=(.5,-.18))
 save(fig,'fig6_replacements')

def tables(d):
 f=lambda m,s:f'{m:.2f} ± {s:.2f}'
 t=core.copy();t['acc']=[f(a,b) for a,b in zip(t.test_accuracy_mean,t.test_accuracy_sample_sd)]
 t.pivot_table(index='method',columns=['dataset','batch_size'],values='acc',aggfunc='first').reindex(['plain','resnet','two_skip','memory_fixed','memory_learned']).to_csv(T/'table_core.csv')
 eq.to_csv(T/'table_tost_all.csv',index=False);d.to_csv(T/'table_depth.csv',index=False)
 pat.to_csv(T/'table_pattern.csv',index=False);rep.to_csv(T/'table_replacements.csv',index=False);lat.to_csv(T/'table_latency_phase3_idle.csv',index=False)

fig_schematic();fig_core();d=fig_depth();fig_coef();fig_interv();fig_rep();tables(d)
print('TOST source:',EQ.name);print(d.round(2).to_string())
