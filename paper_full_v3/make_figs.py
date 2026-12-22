#!/usr/bin/env python3
"""New figures of the combined v3 report (read-only on results; reads paper_full_v3/data_compute, data_bridge).
Usage: ~/venvs/report/bin/python paper_full_v3/make_figs.py"""
from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;D=H/'data_compute';B=H/'data_bridge';F=H/'figs';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'legend.fontsize':6,'xtick.labelsize':6,'ytick.labelsize':6,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1})
C=pd.read_csv(D/'coefficients_summary.csv');C=C[C.dataset=='cifar100']
fig,ax=plt.subplots(1,2,figsize=(3.4,2.0),gridspec_kw=dict(width_ratios=[2,1.1]))
for root,lab,col,mk in [('results_prev','core (5 seeds)','#d62728','o'),('results_sd','stoch. depth (3)','#1f77b4','s')]:
 d=C[(C.root==root)&(C.method=='memory_learned')&(C.blocks==5)].sort_values('block');x=np.arange(len(d))
 ax[0].errorbar(x,d.beta_mean,d.beta_std,fmt=mk+'-',ms=2.5,capsize=1,color=col,label=lab)
ax[0].set_xticks(x,d.block.astype(int));ax[0].set_xlabel('eligible block (ResNet-32)');ax[0].set_ylabel(r'learned $\beta_l$');ax[0].axhline(0,color='k',lw=.4)
for b in [3.5,7.5]:ax[0].axvline(b,color='grey',lw=.4,ls=':')
ax[0].set_ylim(-1.15,1.15);ax[0].set_title('ResNet-32, Mem-learned')
for root,m,lab,col,mk in [('results_shallow_b3','memory_learned',r'Mem-learned $\beta$','#d62728','o'),('results_hist_b3','lm_resnet','LM-ResNet $k$','#2ca02c','^')]:
 d=C[(C.root==root)&(C.method==m)].sort_values('block');x=np.arange(len(d));y=d.beta_mean.clip(upper=1.6);e=d.beta_std.where(d.beta_mean<=1.6,0)
 ax[1].errorbar(x,y,e,fmt=mk+'-',ms=2.5,capsize=1,color=col,label=lab)
 if m=='lm_resnet':ax[1].annotate(f'{d.beta_mean.iloc[-1]:.1f}',(x[-1],1.6),textcoords='offset points',xytext=(-12,-2),fontsize=5.5,color=col)
ax[1].set_xticks(x,d.block.astype(int));ax[1].set_xlabel('block (ResNet-20)');ax[1].axhline(0,color='k',lw=.4);ax[1].axhline(1,color='grey',lw=.4,ls='--');ax[1].set_ylim(-1.15,1.75);ax[1].set_title('ResNet-20 (3 seeds)')
for b in [1.5,3.5]:ax[1].axvline(b,color='grey',lw=.4,ls=':')
h0,l0=ax[0].get_legend_handles_labels();h1,l1=ax[1].get_legend_handles_labels();fig.legend(h0+h1,l0+l1,frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.0),fontsize=5.5,handletextpad=.3,columnspacing=.8);fig.tight_layout(pad=.3,rect=(0,0,1,.9));fig.savefig(F/'fig_coef_models.png',dpi=300);plt.close(fig)
L=pd.read_csv(B/'block_link.csv');fig,ax=plt.subplots(1,2,figsize=(3.4,1.9),sharey=True)
for a,ds,t in zip(ax,['cifar10','cifar100'],['CIFAR-10','CIFAR-100']):
 for j,(m,lab,col) in enumerate([('resnet','ResNet','#4C4C4C'),('memory_fixed','Mem-fixed','#1f77b4'),('memory_learned','Mem-learned','#d62728')]):
  d=L[(L.dataset==ds)&(L.method==m)].sort_values('block');x=np.arange(len(d));a.bar(x+(j-1)*.27,d.lesion_drop,.27,color=col,label=lab)
 a.set_xticks(x,d.block.astype(int));a.set_title(t)
 for b in [3.5,7.5]:a.axvline(b,color='grey',lw=.4,ls=':')
ax[0].set_ylabel('accuracy drop (pp)');fig.supxlabel('eligible block skipped for all images',fontsize=7,y=.02);fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.0))
fig.tight_layout(pad=.3,rect=(0,.03,1,.9));fig.savefig(F/'fig_lesion_blocks.png',dpi=300);plt.close(fig)
A=pd.read_csv(D/'aig_eval.csv');cols=[c for c in A.columns if c.startswith('open_b')];fig,ax=plt.subplots(figsize=(3.4,1.5))
x=np.arange(len(cols));ax.errorbar(x,A[cols].mean(),A[cols].std(),fmt='o-',ms=2.5,capsize=1,color='#ff7f0e');ax.axhline(.7,color='grey',lw=.5,ls='--');ax.text(len(cols)-1,.71,'target t = 0.7',ha='right',fontsize=5.5,color='grey')
ax.set_xticks(x,[c[6:] for c in cols]);ax.set_xlabel('eligible block');ax.set_ylabel('open rate (eval.)');ax.set_ylim(.6,1.03)
for b in [3.5,7.5]:ax.axvline(b,color='grey',lw=.4,ls=':')
fig.tight_layout(pad=.3);fig.savefig(F/'fig_aig_open.png',dpi=300);plt.close(fig);print(sorted(p.name for p in F.iterdir()))
