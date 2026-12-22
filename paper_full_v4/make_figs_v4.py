#!/usr/bin/env python3
"""New figures of the v4 report (read-only; reads paper_full_v4/data_v4 from collect_v4.py). Same style as paper_full_v3/make_figs.py.
Usage: ~/venvs/report/bin/python paper_full_v4/make_figs_v4.py"""
from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;D=H/'data_v4';F=H/'figs_v4';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'legend.fontsize':6,'xtick.labelsize':6,'ytick.labelsize':6,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1})
COL=dict(sdprot='#4C4C4C',gatesd='#1f77b4',gatesd_smooth='#17becf',modprot='#ff7f0e',ref_sd_v1='#9467bd',ref_resnet32='#2ca02c',ref_resnet20='#8c564b')
NAME=dict(sdprot='SD-prot',gatesd='Gate-SD',gatesd_smooth='Gate-SD + smooth',modprot='MoD-prot (learned router)',ref_sd_v1='SD v1 (random drops, all blocks)',ref_resnet32='ResNet-32',ref_resnet20='ResNet-20')
# 1 bounded vs tanh coefficients
c=pd.read_csv(D/'bounded_coef.csv');fig,ax=plt.subplots(1,2,figsize=(3.4,1.75),sharex=True)
for lab,col,mk,nm in [('tanh','#d62728','o',r'tanh, $\beta\in(-1,1)$'),('bounded','#1f77b4','s',r'sigmoid, $\beta\in(0,1)$')]:
 d=c[c.model==lab].sort_values('block');x=np.arange(len(d))
 ax[0].errorbar(x,d.beta_mean,d.beta_std,fmt=mk+'-',ms=2.3,capsize=1,color=col,label=nm);ax[1].errorbar(x,d.eta_mean,d.eta_std,fmt=mk+'-',ms=2.3,capsize=1,color=col)
for a,t in zip(ax,[r'learned $\beta_l$',r'learned $\eta_l$']):
 a.set_xticks(x,d.block.astype(int));a.set_title(t);a.axhline(0,color='k',lw=.4)
 for b in [3.5,7.5]:a.axvline(b,color='grey',lw=.4,ls=':')
ax[0].set_ylim(-1.15,1.15);ax[1].set_ylim(-.05,1.05);fig.supxlabel('eligible block (ResNet-32, CIFAR-100)',fontsize=7,y=.02)
fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.0));fig.tight_layout(pad=.3,rect=(0,.04,1,.88));fig.savefig(F/'fig_bounded_coef.png',dpi=300);plt.close(fig)
# 2 compute_v2 trade-off
g=pd.read_csv(D/'v2_groups.csv');ga=pd.read_csv(D/'v2_gate_all_groups.csv');fig,ax=plt.subplots(figsize=(3.4,2.9))
for m in ['sdprot','gatesd','gatesd_smooth','modprot','ref_sd_v1']:
 x=g[g.model==m];full=x[x.kind=='none'];pg=x[x.kind=='pgate'].sort_values('mac');prd=x[x.kind=='prand'].sort_values('mac')
 ax.plot(np.r_[1,pg.mac],np.r_[full.accuracy,pg.accuracy],'o-',ms=2.4,color=COL[m],label=NAME[m]);ax.plot(prd.mac,prd.accuracy,'x--',ms=3,lw=.7,color=COL[m])
 pl=x[x.kind=='plesion'];ax.plot(pl.mac,pl.accuracy,'D',ms=3,mfc='none',color=COL[m])
s=ga[(ga.model=='sdprot')&(ga.gate=='lesionrank')&(ga.rate>0)];ax.plot(s.mac,s.accuracy,'D:',ms=3,lw=.7,color=COL['sdprot'],mfc=COL['sdprot'])
for m,mac in [('ref_resnet32',1.0),('ref_resnet20',40.82/69.12)]:
 y=float(g[(g.model==m)&(g.kind=='none')].accuracy.iloc[0]);ax.plot(mac,y,'*',ms=7,color=COL[m],label=NAME[m]+' (full)')
ax.set_xlabel('conv + linear MACs (fraction of ResNet-32)');ax.set_ylabel('accuracy (%), val. 2,500–4,999');ax.set_ylim(60.5,70.6);ax.set_xlim(.56,1.02)
ax.text(.57,61.0,'solid o: gate (EMA / router)  dashed x: rate-matched random\nopen ◇: 3 least-harmful blocks  filled ◇: lesion-rank 25/50%',fontsize=5,color='#444444')
fig.legend(*ax.get_legend_handles_labels(),frameon=False,fontsize=5.2,loc='lower center',ncol=3,handletextpad=.3,columnspacing=.6);fig.tight_layout(pad=.3,rect=(0,.13,1,1));fig.savefig(F/'fig_v2_tradeoff.png',dpi=300);plt.close(fig)
# 3 gate - random
v=pd.read_csv(D/'v2_gate_vs_random.csv');ms=['ref_resnet32','ref_sd_v1','sdprot','gatesd','gatesd_smooth','modprot'];fig,ax=plt.subplots(figsize=(3.4,1.8))
for j,(p,mk) in enumerate([(.25,'o'),(.3625,'s'),(.5,'^')]):
 for i,m in enumerate(ms):
  r=v[(v.model==m)&np.isclose(v.rate,p)].iloc[0];ax.errorbar(i+(j-1)*.22,r['mean'],[[r['mean']-r.ci_low],[r.ci_high-r['mean']]],fmt=mk,ms=2.6,capsize=1,color=COL[m],mfc='white' if j==1 else COL[m])
 ax.plot([],[],mk,ms=2.6,color='k',mfc='white' if j==1 else 'k',label=f'p = {p:g}')
ax.axhline(0,color='k',lw=.4);ax.set_xticks(range(len(ms)),['ResNet-32','SD v1','SD-prot','Gate-SD','Gate-SD\n+smooth','MoD-prot'],fontsize=5.6);ax.set_ylabel('gate − random (pp)');ax.set_ylim(-7,6.5)
h,l=ax.get_legend_handles_labels();ax.legend(h,l,frameon=False,ncol=3,loc='upper left',fontsize=5.5);fig.tight_layout(pad=.3);fig.savefig(F/'fig_v2_gate_vs_random.png',dpi=300);plt.close(fig)
# 4 gate-sd: drop vs MACs for the three SD models
G=pd.read_csv(D/'gatesd_groups.csv');fig,ax=plt.subplots(1,3,figsize=(3.4,1.7),sharey=True)
for a,(m,t) in zip(ax,[('resnet','ResNet + SD'),('memory_fixed','Mem-fixed + SD'),('memory_learned','Mem-learned + SD')]):
 for gate,lab,col,st in [('ema','EMA gate','#1f77b4','o-'),('random_ema','random','#7f7f7f','x--'),('lesionrank','lesion-rank','#2ca02c','D-'),('distributed','distributed','#d62728','s:')]:
  d=G[(G.method==m)&(G.gate==gate)].sort_values('mac_fraction_mean',ascending=False);a.plot(d.mac_fraction_mean,d.drop_pp_mean,st,ms=2.4,color=col,label=lab)
 a.set_title(t,fontsize=6.3);a.axhline(0,color='k',lw=.4);a.set_xlim(1.0,.55)
ax[0].set_ylabel('accuracy change (pp)');fig.supxlabel('MAC fraction',fontsize=7,y=.02);fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.0),fontsize=5.5)
fig.tight_layout(pad=.3,rect=(0,.04,1,.88));fig.savefig(F/'fig_gatesd.png',dpi=300);plt.close(fig);print(sorted(p.name for p in F.iterdir()))
