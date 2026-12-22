#!/usr/bin/env python3
"""Summaries for gate_eval.py outputs (CPU, reads result.json only).
Primary (PROTOCOL.md A): history gate minus matched random, same checkpoint, paired over seeds; Holm over the 36 primary contrasts.
Secondary: memory minus ResNet in accuracy drop from full inference at the same condition (paired by seed); oracle minus random headroom."""
import csv,json,math,statistics,sys
from pathlib import Path

def tstats(d):
 from scipy import stats
 n=len(d);m=statistics.mean(d);sd=statistics.stdev(d) if n>1 else float('nan')
 if n<2 or sd==0:return dict(n=n,mean=m,sd=sd,ci_low=float('nan'),ci_high=float('nan'),p=float('nan'))
 h=stats.t.ppf(.975,n-1)*sd/math.sqrt(n);return dict(n=n,mean=m,sd=sd,ci_low=m-h,ci_high=m+h,p=float(stats.ttest_1samp(d,0).pvalue))

def holm(ps):
 order=sorted(range(len(ps)),key=lambda i:ps[i]);out=[1.]*len(ps);run=0.
 for r,i in enumerate(order):run=max(run,min(1.,(len(ps)-r)*ps[i]));out[i]=run
 return out

def write(path,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with open(path,'w',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def main(root):
 root=Path(root);dest=root/'summary';dest.mkdir(exist_ok=True);flat=[];per={}
 for f in sorted((root/'runs').glob('*/result.json')):
  r=json.loads(f.read_text());c=r['config'];full=next(x for x in r['conditions'] if x['condition']=='full')['accuracy']
  for x in r['conditions']:
   row=dict(run_id=c['run_id'],dataset=c['dataset'],method=c['method'],seed=c['seed'],condition=x['condition'],gate=x['gate'],rate=x['rate'],random_seed=x['random_seed'],accuracy=x['accuracy'],drop_pp=x['accuracy']-full,mac_fraction=x['mac_fraction'],mean_skip_fraction=x['mean_skip_fraction']);flat.append(row)
   per.setdefault((c['dataset'],c['method'],c['seed']),{})[x['condition']]=row
  if r.get('latency'):
   for p,l in r['latency'].items():flat.append(dict(run_id=c['run_id'],dataset=c['dataset'],method=c['method'],seed=c['seed'],condition=f'latency_p{p}',**{f'{m}_median_ms':v['median_ms'] for m,v in l.items()}))
 write(dest/'runs.csv',flat)
 groups={}
 for r in flat:
  if 'accuracy' not in r:continue
  key=(r['dataset'],r['method'],r['gate'],r['rate']);groups.setdefault(key,[]).append(r)
 g=[]
 for k,rs in sorted(groups.items(),key=lambda kv:tuple(map(str,kv[0]))):
  # random rows: average realizations within a checkpoint first
  by={}
  for r in rs:by.setdefault(r['seed'],[]).append(r)
  acc=[statistics.mean(x['accuracy'] for x in v) for v in by.values()];drop=[statistics.mean(x['drop_pp'] for x in v) for v in by.values()];mac=[statistics.mean(x['mac_fraction'] for x in v) for v in by.values()]
  g.append(dict(dataset=k[0],method=k[1],gate=k[2],rate=k[3],n_seeds=len(acc),accuracy_mean=statistics.mean(acc),accuracy_sd=statistics.stdev(acc) if len(acc)>1 else '',drop_pp_mean=statistics.mean(drop),mac_fraction_mean=statistics.mean(mac)))
 write(dest/'groups.csv',g)
 prim=[];sec=[];head=[]
 keys=sorted({(d,m) for d,m,s in per})
 for d,m in keys:
  seeds=sorted(s for dd,mm,s in per if (dd,mm)==(d,m))
  for gate in ['ema','prev','oracle']:
   for p in [.1,.25,.5]:
    diffs=[]
    for s in seeds:
     c=per[(d,m,s)];rnd=[v['accuracy'] for k,v in c.items() if k.startswith(f'random_{gate}_p{p}_')]
     if f'{gate}_p{p}' in c and rnd:diffs.append(c[f'{gate}_p{p}']['accuracy']-statistics.mean(rnd))
    if diffs:(head if gate=='oracle' else prim).append(dict(dataset=d,method=m,gate=gate,rate=p,contrast='gate-random',**tstats(diffs)))
 hp=holm([r['p'] if r['p']==r['p'] else 1. for r in prim])
 for r,h in zip(prim,hp):r['p_holm_36']=h
 write(dest/'primary_gate_vs_random.csv',prim);write(dest/'oracle_vs_random.csv',head)
 conds=sorted({k for v in per.values() for k in v if not k.startswith('random_') and k!='full'})
 for d in sorted({k[0] for k in per}):
  for m in ['memory_fixed','memory_learned']:
   for cond in conds:
    diffs=[per[(d,m,s)][cond]['drop_pp']-per[(d,'resnet',s)][cond]['drop_pp'] for dd,mm,s in per if (dd,mm)==(d,m) and (d,'resnet',s) in per and cond in per[(d,m,s)] and cond in per[(d,'resnet',s)]]
    if diffs:sec.append(dict(dataset=d,method=m,condition=cond,contrast='drop(memory)-drop(resnet)',**tstats(diffs)))
 write(dest/'secondary_memory_vs_resnet_drop.csv',sec)
 print(f'{len(per)} checkpoints summarized -> {dest}')

if __name__=='__main__':main(sys.argv[1])
