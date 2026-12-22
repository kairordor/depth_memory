#!/usr/bin/env python3
"""Read-only: gather phase-4 (previous-read) numbers + figures for the two-column paper. Writes only into paper_twocol_v1/{data,figs}.
Usage: ~/venvs/report/bin/python paper_twocol_v1/collect.py /home/jem/experiments/depth_memory_study"""
import sys,glob,json
from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
R=Path(sys.argv[1] if len(sys.argv)>1 else '.');O=R/'paper_twocol_v1';D=O/'data';F=O/'figs';D.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'legend.fontsize':6,'xtick.labelsize':6,'ytick.labelsize':6,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1})
COL={'resnet':'#4C4C4C','memory_fixed':'#1f77b4','memory_learned':'#d62728','two_skip':'#2ca02c','plain':'#9467bd','memory_pattern':'#ff7f0e','memory_pattern_stage3':'#8c564b'}
LAB={'resnet':'ResNet','memory_fixed':'Mem-fixed','memory_learned':'Mem-learned','two_skip':'Two-skip','plain':'Plain','memory_pattern':'Mem-pattern','memory_pattern_stage3':'Mem-pattern-S3'}
def runinfo(n):
 p=n.split('_');i=next(k for k,x in enumerate(p) if x.startswith('b') and x[1:].isdigit());return dict(dataset=p[0],method='_'.join(p[1:i]),batch=int(p[i][1:]),seed=int(p[i+1][1:]),run=n)
def load(root,sub,methods='*_memory_*'):
 out=[]
 for r in sorted(glob.glob(str(R/root/'runs'/methods))):
  f=Path(r)/sub
  if f.exists():out.append(pd.read_csv(f).assign(study=root,**runinfo(Path(r).name)))
 return pd.concat(out) if out else pd.DataFrame()
N={}
# accuracy tables
S={k:R/k/'summary' for k in ['results_prev','results_pattern_prev','results_depth_b10_prev','results_depth_b18_prev','replacement_results_prev','results']}
g={k:pd.read_csv(S[k]/'groups.csv') for k in S};p={k:pd.read_csv(S[k]/'paired_vs_resnet.csv') for k in S if (S[k]/'paired_vs_resnet.csv').exists()}
for k,v in g.items():v.to_csv(D/f'groups_{k}.csv',index=False)
pd.read_csv(S['replacement_results_prev']/'paired_accuracy.csv').to_csv(D/'paired_replacements_prev.csv',index=False)
for k,v in p.items():
 v=v[v.method!='resnet'];q=v.groupby(['dataset','method','batch_size']).paired_test_accuracy_delta_pp.agg(['mean','std','count','min','max']).reset_index();q.to_csv(D/f'paired_{k}.csv',index=False)
eq=R/'analysis/equivalence_prev.csv'
if eq.exists():pd.read_csv(eq).to_csv(D/'equivalence_prev.csv',index=False)
# coefficients + interventions (selected checkpoint)
co=pd.concat([load(k,'selected/diagnostics/coefficients.csv') for k in ['results_prev','results','results_pattern_prev','results_depth_b10_prev','results_depth_b18_prev']])
ef=pd.concat([load(k,'selected/interventions/effects.csv') for k in ['results_prev','results','results_pattern_prev','results_depth_b10_prev','results_depth_b18_prev']])
co.to_csv(D/'coefficients.csv',index=False);ef.to_csv(D/'interventions.csv',index=False)
cs=co.groupby(['study','dataset','method','batch','stage','block'])[['eta','beta']].agg(['mean','std']).reset_index();cs.columns=['_'.join(c).strip('_') for c in cs.columns];cs.to_csv(D/'coefficients_summary.csv',index=False)
es=ef.groupby(['study','dataset','method','batch','kind','block']).agg(delta_mean=('delta_accuracy_pp','mean'),delta_sd=('delta_accuracy_pp','std'),flip_mean=('prediction_change_fraction','mean'),base=('baseline_accuracy','mean'),n=('seed','count')).reset_index();es.to_csv(D/'interventions_summary.csv',index=False)
# Fig 1: paired delta vs ResNet, core previous read
v=p['results_prev'];v=v[v.method!='resnet']
fig,ax=plt.subplots(1,2,figsize=(3.4,2.1),sharey=False)
for a,ds in zip(ax,['cifar10','cifar100']):
 ms=['two_skip','memory_fixed','memory_learned']
 for j,m in enumerate(ms):
  for i,b in enumerate([16,32,128]):
   d=v[(v.dataset==ds)&(v.method==m)&(v.batch_size==b)].paired_test_accuracy_delta_pp;x=i+(j-1)*.22
   a.scatter(np.full(len(d),x),d,s=4,color=COL[m],alpha=.45,lw=0);a.errorbar(x,d.mean(),d.std(),fmt='o',ms=3,color=COL[m],capsize=1.5,label=LAB[m] if i==0 else None)
 a.axhline(0,color='k',lw=.6);a.axhspan(-.5,.5,color='0.9',zorder=0);a.set_xticks([0,1,2],['16','32','128']);a.set_xlabel('training batch');a.set_title({'cifar10':'CIFAR-10','cifar100':'CIFAR-100'}[ds])
ax[0].set_ylabel('$\\Delta$ test acc. vs ResNet (pp)');fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.0),handletextpad=.2)
fig.tight_layout(pad=.3,rect=(0,0,1,.9));fig.savefig(F/'fig_core_delta.png',dpi=300);plt.close(fig)
# Fig 2: learned coefficients per block, b128, previous read
c=cs[(cs.study=='results_prev')&(cs.method=='memory_learned')&(cs.batch==128)]
fig,ax=plt.subplots(2,1,figsize=(3.4,2.6),sharex=True)
for a,var in zip(ax,['eta','beta']):
 for ds,mk in [('cifar10','o'),('cifar100','s')]:
  d=c[c.dataset==ds].sort_values('block');a.errorbar(d.block,d[var+'_mean'],d[var+'_std'],fmt=mk+'-',ms=2.5,capsize=1.2,label={'cifar10':'CIFAR-10','cifar100':'CIFAR-100'}[ds],color='#1f77b4' if ds=='cifar10' else '#d62728')
 for x in [5,10]:a.axvline(x,color='0.6',lw=.6,ls=':')
 a.set_ylabel({'eta':'$\\eta$ (write)','beta':'$\\beta$ (read)'}[var]);a.axhline(0 if var=='beta' else .5,color='0.75',lw=.5)
ax[0].legend(frameon=False,ncol=2,loc='lower left');ax[1].set_xlabel('block index (dotted: stage boundaries)');ax[1].set_xticks(range(1,15))
fig.tight_layout(pad=.3);fig.savefig(F/'fig_coefficients.png',dpi=300);plt.close(fig)
# Fig 3: all-block interventions, previous read
e=es[(es.study=='results_prev')&(es.block==-1)]
fig,ax=plt.subplots(1,2,figsize=(3.4,2.1),sharey=True)
K=['bypass_read','freeze_write','shuffle'];KC={'bypass_read':'#1f77b4','freeze_write':'#2ca02c','shuffle':'#d62728'};KL={'bypass_read':'bypass read','freeze_write':'freeze write','shuffle':'shuffle'}
for a,ds in zip(ax,['cifar10','cifar100']):
 lab=[]
 for i,(m,b) in enumerate([(m,b) for m in ['memory_fixed','memory_learned'] for b in [16,32,128]]):
  for j,k in enumerate(K):
   r=e[(e.dataset==ds)&(e.method==m)&(e.batch==b)&(e.kind==k)]
   if len(r):a.bar(i+(j-1)*.27,r.delta_mean.iloc[0],.27,yerr=r.delta_sd.iloc[0],color=KC[k],error_kw=dict(lw=.5,capsize=1),label=KL[k] if i==0 else None)
  lab.append(('F' if m=='memory_fixed' else 'L')+str(b))
 a.set_xticks(range(len(lab)),lab,rotation=0);a.set_title({'cifar10':'CIFAR-10','cifar100':'CIFAR-100'}[ds]);a.axhline(0,color='k',lw=.5)
ax[0].set_ylabel('$\\Delta$ val. acc. (pp)');fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.0))
fig.tight_layout(pad=.3,rect=(0,0,1,.9));fig.savefig(F/'fig_interventions.png',dpi=300);plt.close(fig)
# Fig 4: depth scaling (CIFAR-100, b128): 32/62/110 blocks
rows=[]
for k,L in [('results_prev',32),('results_depth_b10_prev',62),('results_depth_b18_prev',110)]:
 q=g[k];q=q[(q.dataset=='cifar100')&(q.batch_size==128)&q.method.isin(['resnet','memory_fixed','memory_learned'])]
 for _,r in q.iterrows():rows.append(dict(depth=L,method=r.method,mean=r.test_accuracy_mean,sd=r.test_accuracy_sample_sd,n=r.n))
dp=pd.DataFrame(rows);dp.to_csv(D/'depth_scaling.csv',index=False)
fig,a=plt.subplots(figsize=(3.4,1.7))
for j,m in enumerate(['resnet','memory_fixed','memory_learned']):
 d=dp[dp.method==m].sort_values('depth');a.errorbar(np.arange(3)+(j-1)*.08,d['mean'],d['sd'],fmt='o-',ms=3,capsize=1.5,color=COL[m],label=LAB[m])
a.set_xticks(range(3),['ResNet-32','ResNet-62','ResNet-110']);a.set_ylabel('CIFAR-100 test acc. (%)');a.legend(frameon=False)
fig.tight_layout(pad=.3);fig.savefig(F/'fig_depth.png',dpi=300);plt.close(fig)
print('written',sorted(x.name for x in D.iterdir()),sorted(x.name for x in F.iterdir()))
