#!/usr/bin/env python3
"""Read-only: links phase-4 per-block diagnostics (results_prev, batch 128, selected checkpoint) to the Test-A lesion drop per block.
Writes paper_full_v3/data_bridge/block_link.csv (+ correlations). Usage: ~/venvs/report/bin/python paper_full_v3/collect_bridge.py"""
import json
from pathlib import Path
import pandas as pd,numpy as np
rk=lambda s:s.rank()
H=Path(__file__).resolve().parent;R=H.parent;O=H/'data_bridge';O.mkdir(exist_ok=True)
rows=[]
for f in sorted((R/'results_prev/runs').glob('*/selected/diagnostics/behavior_blocks.csv')):
 c=json.loads((f.parents[2]/'config.json').read_text())
 if c['batch_size']!=128 or c['method'] not in ['resnet','memory_fixed','memory_learned'] or (c['method']=='memory_fixed' and (c.get('eta'),c.get('beta'))!=(.5,.5)):continue
 d=pd.read_csv(f);d=d[d.entry==0]
 for r in d.itertuples():rows.append(dict(dataset=c['dataset'],method=c['method'],seed=c['seed'],block=int(r.block),eta=r.eta,beta=r.beta,rel_branch=r.residual_rms/r.input_rms,cos_branch_shortcut=r.residual_shortcut_cosine,rel_shortcut_shift=r.shortcut_input_relative_change))
D=pd.DataFrame(rows)
g=pd.read_csv(H/'data_compute/gate_blocks.csv');g=g[g.condition=='lesion_drop'].rename(columns={'rate':'lesion_drop'})[['dataset','method','seed','block','lesion_drop']]
D=D.merge(g,on=['dataset','method','seed','block'],how='left');D.to_csv(O/'block_link_runs.csv',index=False)
A=D.groupby(['dataset','method','block']).mean(numeric_only=True).drop(columns='seed').reset_index();A.to_csv(O/'block_link.csv',index=False)
cr=[]
for (ds,m),x in A.groupby(['dataset','method']):
 for v in ['rel_branch','cos_branch_shortcut','rel_shortcut_shift','beta']:
  if x[v].std()>1e-9:rho=float(np.corrcoef(rk(x[v]),rk(x.lesion_drop))[0,1]);p=np.nan;cr.append(dict(dataset=ds,method=m,var=v,spearman=rho,p=p,n=len(x)))
pd.DataFrame(cr).to_csv(O/'block_link_corr.csv',index=False);print(A.round(3).to_string());print(pd.DataFrame(cr).round(3).to_string())
