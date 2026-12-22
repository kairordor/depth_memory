#!/usr/bin/env python3
"""Read-only: collect phase-4 (previous-read) numbers for the paper draft. Writes only into paper_draft_v1/data."""
import glob,sys,json
from pathlib import Path
import pandas as pd
R=Path(sys.argv[1] if len(sys.argv)>1 else '.');O=R/'paper_draft_v1/data';O.mkdir(parents=True,exist_ok=True)
def runs(root,pat):
 return sorted(p for p in glob.glob(str(R/root/'runs'/pat)))
coef=[];eff=[]
for root in ['results_prev','results_depth_b10_prev','results_depth_b18_prev','results_pattern_prev']:
 for run in runs(root,'*_memory_*'):
  n=Path(run).name;p=n.split('_');ds=p[0];method='_'.join(p[1:p.index(next(x for x in p if x.startswith('b') and x[1:].isdigit()))]);bs=int(next(x for x in p if x.startswith('b') and x[1:].isdigit())[1:]);seed=int(next(x for x in p if x.startswith('s') and x[1:].isdigit())[1:])
  meta=dict(study=root,dataset=ds,method=method,batch=bs,seed=seed,run=n)
  c=Path(run)/'selected/diagnostics/coefficients.csv'
  if c.exists():d=pd.read_csv(c);d=d.assign(**meta);coef.append(d)
  e=Path(run)/'selected/interventions/effects.csv'
  if e.exists():d=pd.read_csv(e);d=d.assign(**meta);eff.append(d)
coef=pd.concat(coef);eff=pd.concat(eff)
coef.to_csv(O/'coefficients_prev.csv',index=False);eff.to_csv(O/'interventions_prev.csv',index=False)
cs=coef.groupby(['study','dataset','method','batch','block','stage'])[['eta','beta']].agg(['mean','std']).reset_index();cs.columns=['_'.join(c).strip('_') for c in cs.columns];cs.to_csv(O/'coefficients_prev_summary.csv',index=False)
es=eff.groupby(['study','dataset','method','batch','kind','block'])['delta_accuracy_pp'].agg(['mean','std','count']).reset_index();es.to_csv(O/'interventions_prev_summary.csv',index=False)
print(len(coef),'coef rows',len(eff),'effect rows');print(eff.study.value_counts())
