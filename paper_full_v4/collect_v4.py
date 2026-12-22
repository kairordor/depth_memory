#!/usr/bin/env python3
"""Collector for the v4 report (Claude, 2026-12-22, jem's request). READ-ONLY on every results folder; writes only paper_full_v4/data_v4.
New material since v3: (1) bounded read beta = sigmoid (results_bounded, C100 R32 b128, 5 seeds); (2) gate-sd = protocol A on the 9 SD checkpoints
(compute_v1/results_gate_sd); (3) compute_v2 = training ResNet-32 to be skipped as deployed (sdprot / gatesd / gatesd_smooth / modprot, 3 seeds) and its
protected-skipping evaluation (compute_v2/eval, compute_v2/gate_all). Paired 95% CIs by seed with t quantiles (n = 3 or 5).
Usage: ~/venvs/report/bin/python paper_full_v4/collect_v4.py"""
import json,glob
from pathlib import Path
import pandas as pd,numpy as np
H=Path(__file__).resolve().parent;R=H.parent;D=H/'data_v4';D.mkdir(exist_ok=True)
T975={1:12.706,2:4.303,3:3.182,4:2.776}
def pci(d):
 d=np.asarray(d,float);n=len(d);m=d.mean();h=T975[n-1]*d.std(ddof=1)/np.sqrt(n);return dict(n=n,mean=m,ci_low=m-h,ci_high=m+h)
def runs(root,m,ds='cifar100'):
 o={}
 for f in glob.glob(str(R/root/'runs'/f'{ds}_{m}_b128_s*/result.json')):
  j=json.load(open(f));o[j['config']['seed']]=j
 return o
# ---------- 1 bounded read
B=runs('results_bounded','memory_learned');Tn=runs('results_prev','memory_learned');Rn=runs('results_bounded','resnet');Fx=runs('results_bounded','memory_fixed')
rows=[]
for lab,a,b in [('bounded - resnet',B,Rn),('bounded - tanh',B,Tn),('tanh - resnet',Tn,Rn),('fixed - resnet',Fx,Rn)]:
 s=sorted(set(a)&set(b))
 for met,k in [('test_acc','accuracy'),('test_nll','loss')]:rows.append(dict(contrast=lab,metric=met,**pci([a[x]['test'][k]-b[x]['test'][k] for x in s])))
pd.DataFrame(rows).to_csv(D/'bounded_paired.csv',index=False)
pd.DataFrame([dict(model=lab,seed=s,test_acc=j['test']['accuracy'],test_nll=j['test']['loss'],val_acc=j['validation']['accuracy'],epoch=j['selected_epoch']) for lab,S in [('bounded',B),('tanh',Tn),('resnet',Rn),('fixed',Fx)] for s,j in S.items()]).to_csv(D/'bounded_runs.csv',index=False)
cr=[]
for lab,root in [('bounded','results_bounded'),('tanh','results_prev')]:
 for f in glob.glob(str(R/root/'runs/cifar100_memory_learned_b128_s*/selected/diagnostics/coefficients.csv')):
  d=pd.read_csv(f);d['model']=lab;cr.append(d)
c=pd.concat(cr).groupby(['model','block'])[['eta','beta']].agg(['mean','std']);c.columns=['_'.join(x) for x in c.columns];c.reset_index().to_csv(D/'bounded_coef.csv',index=False)
ir=[]
for lab,S in [('bounded',B),('tanh',Tn),('fixed',Fx)]:
 for s,j in S.items():
  for e in j['intervention_effects']:ir.append(dict(model=lab,seed=s,kind=e['kind'],block=e['block'],delta=e['delta_accuracy_pp']))
pd.DataFrame(ir).groupby(['model','kind','block']).delta.agg(['mean','std']).reset_index().to_csv(D/'bounded_interv.csv',index=False)
# ---------- 2 gate-sd (compute_v1 protocol A on SD checkpoints)
GS=R/'compute_v1/results_gate_sd/summary'
for n in ['groups','primary_gate_vs_random','secondary_memory_vs_resnet_drop','oracle_vs_random']:pd.read_csv(GS/f'{n}.csv').to_csv(D/f'gatesd_{n}.csv',index=False)
# ---------- 3 compute_v2
E=R/'compute_v2/eval';cond=pd.read_csv(E/'conditions.csv');cond.to_csv(D/'v2_conditions.csv',index=False)
pd.read_csv(E/'groups.csv').to_csv(D/'v2_groups.csv',index=False);pd.read_csv(E/'gate_vs_random.csv').to_csv(D/'v2_gate_vs_random.csv',index=False)
m=cond.groupby(['model','seed','kind','rate'])[['accuracy','mac_fraction','skipped_mean','skipped_sd','frac_ge4']].mean().reset_index()
def acc(model,kind,rate=0.):return m[(m.model==model)&(m.kind==kind)&np.isclose(m.rate,rate)].set_index('seed').accuracy
ga=[]
for v in ['sdprot','gatesd','gatesd_smooth']:
 x=pd.read_csv(R/f'compute_v2/gate_all/{v}/summary/runs.csv');x['model']=v;ga.append(x)
ga=pd.concat(ga);ga.to_csv(D/'v2_gate_all_runs.csv',index=False)
gam=ga.groupby(['model','seed','gate','rate']).agg(accuracy=('accuracy','mean'),mac=('mac_fraction','mean')).reset_index();gam.groupby(['model','gate','rate']).agg(accuracy=('accuracy','mean'),accuracy_sd=('accuracy','std'),mac=('mac','mean')).reset_index().to_csv(D/'v2_gate_all_groups.csv',index=False)
def gal(model,gate,rate):return gam[(gam.model==model)&(gam.gate==gate)&np.isclose(gam.rate,rate)].set_index('seed').accuracy
def te(root):
 o={}
 for f in glob.glob(str(R/root/'runs/cifar100_resnet_b128_s*/result.json')):j=json.load(open(f));o[j['config']['seed']]=(j['test']['accuracy'],j['test']['loss'],j['validation']['accuracy'])
 return o
TE={k:te(r) for k,r in [('sdprot','compute_v2/results_sdprot'),('gatesd','compute_v2/results_gatesd'),('gatesd_smooth','compute_v2/results_gatesd_smooth'),('modprot','compute_v2/results_modprot'),('sd_v1','compute_v1/results_sd'),('resnet20','compute_v1/results_shallow_b3'),('resnet32','results_prev')]}
pd.DataFrame([dict(model=k,seed=s,test_acc=v[0],test_nll=v[1],val_acc=v[2]) for k,d in TE.items() for s,v in d.items() if s in (0,4,42)]).to_csv(D/'v2_test.csv',index=False)
P=[];p=.3625
def add(lab,a,b):
 s=sorted(set(a.index)&set(b.index));P.append(dict(contrast=lab,**pci([a[k]-b[k] for k in s])))
add('gatesd pgate - sdprot prand (p .3625)',acc('gatesd','pgate',p),acc('sdprot','prand',p))
add('gatesd pgate - sdprot pgate (p .3625)',acc('gatesd','pgate',p),acc('sdprot','pgate',p))
add('modprot pgate - gatesd pgate (p .3625)',acc('modprot','pgate',p),acc('gatesd','pgate',p))
add('modprot pgate - sdprot prand (p .3625)',acc('modprot','pgate',p),acc('sdprot','prand',p))
add('modprot pgate - sdprot plesion3',acc('modprot','pgate',p),acc('sdprot','plesion',3))
add('smooth pgate - gatesd pgate (p .3625)',acc('gatesd_smooth','pgate',p),acc('gatesd','pgate',p))
add('smooth (pgate - prand) - gatesd (pgate - prand)',acc('gatesd_smooth','pgate',p)-acc('gatesd_smooth','prand',p),acc('gatesd','pgate',p)-acc('gatesd','prand',p))
add('smooth full - gatesd full',acc('gatesd_smooth','none'),acc('gatesd','none'))
add('modprot pgate .3625 - R32 full',acc('modprot','pgate',p),acc('ref_resnet32','none'))
add('modprot pgate .5 - R20 full',acc('modprot','pgate',.5),acc('ref_resnet20','none'))
add('sdprot plesion3 - sdprot full',acc('sdprot','plesion',3),acc('sdprot','none'))
add('sdprot plesion3 - R32 full',acc('sdprot','plesion',3),acc('ref_resnet32','none'))
add('sdprot plesion3 - SD v1 plesion3',acc('sdprot','plesion',3),acc('ref_sd_v1','plesion',3))
add('sdprot prand .3625 - SD v1 prand .3625',acc('sdprot','prand',p),acc('ref_sd_v1','prand',p))
for v in ['sdprot','gatesd','gatesd_smooth']:
 add(f'{v} lesion-rank 50% - R20 full',gal(v,'lesionrank',.5),acc('ref_resnet20','none'));add(f'{v} sim-rank 50% - R20 full',gal(v,'simrank',.5),acc('ref_resnet20','none'))
for v in ['sdprot','gatesd','gatesd_smooth','modprot','ref_sd_v1']:add(f'{v} full - R32 full (val)',acc(v,'none'),acc('ref_resnet32','none'))
R32=pd.Series({k:v[0] for k,v in TE['resnet32'].items()})
for v in ['sdprot','gatesd','gatesd_smooth','modprot','sd_v1','resnet20']:add(f'TEST {v} - R32',pd.Series({k:x[0] for k,x in TE[v].items()}),R32)
pd.DataFrame(P).to_csv(D/'v2_paired.csv',index=False);print(pd.DataFrame(P).round(2).to_string());print(sorted(x.name for x in D.iterdir()))
