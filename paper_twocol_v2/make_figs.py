#!/usr/bin/env python3
"""v2 figures (read-only on results): architecture schematic, batch fit, depth fit/calibration, coefficients at three depths.
Usage: ~/venvs/report/bin/python paper_twocol_v2/make_figs.py /home/jem/experiments/depth_memory_study"""
import sys
from pathlib import Path
import pandas as pd,numpy as np,matplotlib,matplotlib.ticker
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
R=Path(sys.argv[1] if len(sys.argv)>1 else '.');O=R/'paper_twocol_v2';F=O/'figs';F.mkdir(parents=True,exist_ok=True);D1=R/'paper_twocol_v1/data'
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','axes.labelcolor':'#191919','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,'lines.linewidth':2})
C={'resnet':'#257de0','memory_fixed':'#f47230','memory_learned':'#00b894','plain':'#8c8c8c','two_skip':'#f2a600'};N={'resnet':'ResNet','memory_fixed':'Mem-fixed','memory_learned':'Mem-learned','plain':'Plain','two_skip':'Two-skip'}
def save(f,n):f.savefig(F/n,dpi=300,bbox_inches='tight');plt.close(f)
# ---- architecture schematic: one stage with the memory lane
f,ax=plt.subplots(figsize=(3.35,2.05));ax.set_xlim(0,10);ax.set_ylim(0,6.1);ax.axis('off')
def box(x,y,w,h,t,fc='#ffffff',ec='#191919',fs=6.6):ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.12',fc=fc,ec=ec,lw=.8));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arr(a,b,c='#191919',ls='-',rad=0):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=6,lw=.8,color=c,linestyle=ls,connectionstyle=f'arc3,rad={rad}'))
xs=[.2,3.0,5.8,8.6];lab=['$x_e$','$x_{e+1}$','$x_{e+2}$','$x_{e+3}$']
for i,x in enumerate(xs):ax.text(x+.1,5.25,lab[i],fontsize=7.5,ha='left')
box(.2,3.3,2.0,1.4,'entry block $e$\n$F_e$ (stride 2)\n$+\\,P(x_e)$',fc='#f2f2f2');box(3.0,3.3,2.0,1.4,'block $e{+}1$\n$F(x)+S$\nReLU');box(5.8,3.3,2.0,1.4,'block $e{+}2$\n$F(x)+S$\nReLU');ax.text(8.65,4.0,'$\\cdots$',fontsize=10,va='center')
for a,b in [(2.2,3.0),(5.0,5.8),(7.8,8.6)]:arr((a,4.0),(b,4.0))
cm=C['memory_learned'];box(.25,.5,1.6,.8,'$M_e{=}P(x_e)$',fc='#e6f7f2',ec=cm,fs=6.2);box(3.4,.5,1.2,.8,'$M_{e+1}$',fc='#e6f7f2',ec=cm);box(6.2,.5,1.2,.8,'$M_{e+2}$',fc='#e6f7f2',ec=cm)
for a,b in [(1.8,3.4),(4.6,6.2),(7.4,8.6)]:arr((a,.9),(b,.9),c=cm)
ax.text(2.6,.25,'$\\times(1-\\eta_{e+1})$',fontsize=6,ha='center',color='#444444');ax.text(5.4,.25,'$\\times(1-\\eta_{e+2})$',fontsize=6,ha='center',color='#444444')
arr((1.2,3.3),(1.2,1.3),c=cm,ls='--');arr((3.35,3.3),(3.9,1.3),c=cm,ls='--');arr((6.15,3.3),(6.7,1.3),c=cm,ls='--')
ax.text(1.1,2.3,'init',fontsize=6,color=cm,ha='right');arr((1.85,1.25),(3.15,3.3),c='#257de0',rad=-.15);arr((4.65,1.25),(5.95,3.3),c='#257de0',rad=-.15);ax.text(2.25,2.55,'read $\\beta$',fontsize=6,color='#257de0',ha='right');ax.text(4.0,2.3,'write $\\eta$',fontsize=6,color=cm,ha='left')
ax.text(5,5.95,'one resolution stage (memory reset at stage entry)',ha='center',fontsize=6.6,color='#444444')
save(f,'fig_arch.png')
# ---- batch: train vs test accuracy at the selected epoch
d=pd.read_csv(O/'data/per_run_fit.csv');d['gap']=d.train_acc_sel-d.test_acc;c32=d[d.depth==32]
f,axs=plt.subplots(1,2,figsize=(3.35,1.75),sharex=True)
for ax,ds,tt in zip(axs,['cifar10','cifar100'],['CIFAR-10','CIFAR-100']):
 for m in ['resnet','memory_learned','plain']:
  g=c32[(c32.dataset==ds)&(c32.method==m)].groupby('batch');b=sorted(g.groups);tr=g.train_acc_sel.mean().loc[b];te=g.test_acc.mean().loc[b]
  ax.plot(range(3),tr,'--',color=C[m],lw=1.4);ax.plot(range(3),te,'-o',color=C[m],ms=3.5,lw=1.6,label=N[m])
 ax.set_xticks(range(3));ax.set_xticklabels(['16','32','128']);ax.set_title(tt);ax.set_xlabel('training batch')
axs[0].set_ylabel('accuracy (%)');h,l=axs[1].get_legend_handles_labels();f.legend(h,l,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.08),handlelength=1.4)
f.tight_layout(w_pad=.6,rect=(0,.07,1,1));save(f,'fig_batch.png')
# ---- depth: test loss and mean true-class probability
c=d[(d.dataset=='cifar100')&(d.batch==128)&d.method.isin(['resnet','memory_fixed','memory_learned'])]
f,axs=plt.subplots(1,2,figsize=(3.35,1.7))
for m in ['resnet','memory_fixed','memory_learned']:
 g=c[c.method==m].groupby('depth');x=sorted(g.groups);xi=np.arange(3)+{'resnet':-.08,'memory_fixed':0,'memory_learned':.08}[m]
 axs[0].errorbar(xi,g.test_loss.mean().loc[x],g.test_loss.std().loc[x],fmt='-o',ms=3.5,lw=1.6,capsize=2,color=C[m],label=N[m])
 axs[1].errorbar(xi,g.p_true_wrong.mean().loc[x],g.p_true_wrong.std().loc[x],fmt='-o',ms=3.5,lw=1.6,capsize=2,color=C[m])
for ax,t in zip(axs,['test loss (NLL)','$\\bar p(y)$ on misclassified']):ax.set_xticks(range(3));ax.set_xticklabels(['32','62','110']);ax.set_xlabel('depth');ax.set_title(t)
axs[0].legend(frameon=False,loc='upper left',handlelength=1.4);f.tight_layout(w_pad=.8);save(f,'fig_depthfit.png')
# ---- learned beta per block, three depths, relative position within the network
cs=pd.read_csv(D1/'coefficients_summary.csv');f,axs=plt.subplots(3,1,figsize=(3.35,3.1),sharey=True)
for ax,(st,n,t) in zip(axs,[('results_prev',5,'ResNet-32'),('results_depth_b10_prev',10,'ResNet-62'),('results_depth_b18_prev',18,'ResNet-110')]):
 x=cs[(cs.study==st)&(cs.dataset=='cifar100')&(cs.method=='memory_learned')&(cs.batch==128)].sort_values('block')
 for s,col in zip(range(3),['#257de0','#f47230','#00b894']):
  y=x[x.block//n==s];ax.bar(y.block,y.beta_mean,width=.75,color=col,yerr=y.beta_std,error_kw=dict(lw=.6,capsize=0,ecolor='#444444'),label=f'stage {s+1}')
 ax.axhline(0,color='#666666',lw=.6);ax.set_ylim(-1.1,1.1);ax.set_ylabel('$\\beta_l$');ax.set_title(t,loc='left',fontsize=7,pad=2);ax.grid(axis='x',visible=False)
axs[-1].set_xlabel('block index $l$ (0-based; entry blocks have no coefficients)');h,l=axs[0].get_legend_handles_labels();f.legend(h,l,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.04),fontsize=6.5,handlelength=1)
f.tight_layout(h_pad=.3,rect=(0,0,1,.97));save(f,'fig_beta_depth.png')
# ---- depth accuracy (same palette as the other v2 figures)
dp=pd.read_csv(D1/'depth_scaling.csv');f,ax=plt.subplots(figsize=(3.35,1.8))
for m in ['resnet','memory_fixed','memory_learned']:
 x=dp[dp.method==m].sort_values('depth');xi=np.arange(3)+{'resnet':-.06,'memory_fixed':0,'memory_learned':.06}[m];ax.errorbar(xi,x['mean'],x['sd'],fmt='-o',ms=3.5,lw=1.6,capsize=2,color=C[m],label=N[m])
ax.set_xticks(range(3));ax.set_xticklabels(['ResNet-32','ResNet-62','ResNet-110']);ax.set_ylabel('test accuracy (%)');ax.legend(frameon=False,loc='upper left',handlelength=1.4);f.tight_layout();save(f,'fig_depth.png')
# ---- stage-3 cumulative feature-norm growth (depth_checks_blocks.csv, read-only checkpoint evaluation)
bp=O/'data/depth_checks_blocks.csv'
if bp.exists():
 b=pd.read_csv(bp);f,axs=plt.subplots(1,2,figsize=(3.35,1.75),sharey=True)
 for ax,dp_ in zip(axs,[62,110]):
  for m in ['resnet','memory_fixed','memory_learned']:
   x=b[(b.depth==dp_)&(b.method==m)&(b.stage==2)].sort_values('block');c_=x.groupby('seed').norm_growth.cumprod();x=x.assign(c=c_.values);y=x.groupby('block').c.agg(['mean','std']);k=np.arange(1,len(y)+1)
   ax.plot(k,y['mean'],'-o',ms=2.5,lw=1.6,color=C[m],label=N[m]);ax.fill_between(k,y['mean']-y['std'],y['mean']+y['std'],color=C[m],alpha=.15,lw=0)
  ax.set_yscale('log');ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True));ax.set_title(f'ResNet-{dp_}, stage 3');ax.set_xlabel('eligible block in stage')
 axs[0].set_ylabel('cumulative $\\|x_{l+1}\\|/\\|x_l\\|$');axs[0].legend(frameon=False,loc='upper left',handlelength=1.4);f.tight_layout(w_pad=.5);save(f,'fig_stage3_growth.png')
print('figs ->',F)
