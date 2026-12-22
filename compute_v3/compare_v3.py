#!/usr/bin/env python3
"""compute_v3 pre-registered contrasts E1-E3 (PROTOCOL.md), read-only on compute_v3/eval (+ symlinked compute_v2/eval/modprot) and run results.
Writes compute_v3/eval/contrasts.csv. Usage: /home/jem/venvs/ml/bin/python compute_v3/compare_v3.py"""
import json,glob
from pathlib import Path
import pandas as pd,numpy as np
from scipy import stats
H=Path(__file__).resolve().parent;R=H.parent;E=H/'eval'
d=pd.read_csv(E/'conditions.csv');m=d.groupby(['model','seed','kind','rate'])['accuracy'].mean().reset_index()
def acc(model,kind,rate):return m[(m.model==model)&(m.kind==kind)&np.isclose(m.rate,rate)].set_index('seed').accuracy
def test(root):
 o={}
 for f in glob.glob(str(R/root/'runs/*/result.json')):j=json.load(open(f));o[j['config']['seed']]=j['test']['accuracy']
 return pd.Series(o)
rows=[]
def add(lab,a,b):
 s=sorted(set(a.index)&set(b.index));dd=np.array([a[k]-b[k] for k in s]);h=stats.t.ppf(.975,len(s)-1)*dd.std(ddof=1)/np.sqrt(len(s))
 rows.append(dict(contrast=lab,n=len(s),mean=dd.mean(),ci_low=dd.mean()-h,ci_high=dd.mean()+h))
for v,tag in [('modhist_v','E1'),('modhist_s','E2')]:
 for p in [.25,.3625,.5]:add(f'{tag} {v} pgate - modprot pgate (p {p})',acc(v,'pgate',p),acc('modprot','pgate',p))
 for p in [.25,.3625,.5]:add(f'E3 {v} pgate - prand (p {p})',acc(v,'pgate',p),acc(v,'prand',p))
 add(f'E3 {v} (pgate-prand) - modprot (pgate-prand) (p 0.3625)',acc(v,'pgate',.3625)-acc(v,'prand',.3625),acc('modprot','pgate',.3625)-acc('modprot','prand',.3625))
 add(f'{v} full (val) - modprot full',acc(v,'none',0),acc('modprot','none',0))
 add(f'TEST {v} - modprot',test(f'compute_v3/results_{v}'),test('compute_v2/results_modprot'))
r=pd.DataFrame(rows);r.to_csv(E/'contrasts.csv',index=False);print(r.round(2).to_string())
