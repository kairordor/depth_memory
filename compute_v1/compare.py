#!/usr/bin/env python3
"""Headline tables for tests B and C (CPU, reads finished result.json files only).
B: SD-trained vs core (no SD) full accuracy; accuracy drop under skipping (from results_gate vs results_gate_sd summaries).
C: ResNet-20 (blocks_per_stage 3) memory vs ResNet-20 and vs ResNet-32 ResNet (results_prev), paired by seed, TOST +-0.5 pp; conv/linear MACs."""
import csv,json,math,statistics,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
from summarize_gate import tstats,write

def results(root,metric='test'):
 out={}
 for f in sorted((root/'runs').glob('*/result.json')):
  r=json.loads(f.read_text());c=r['config']
  if c['batch_size']!=128 or (c['method']=='memory_fixed' and (c['eta'],c['beta'])!=(.5,.5)):continue
  out[(c['dataset'],c['method'],c['seed'])]=r[metric]['accuracy']
 return out

def tost(d,margin=.5):
 from scipy import stats
 n=len(d);m=statistics.mean(d);se=statistics.stdev(d)/math.sqrt(n);t=stats.t
 p=max(t.sf((m+margin)/se,n-1),t.cdf((m-margin)/se,n-1));lo,hi=m-t.ppf(.95,n-1)*se,m+t.ppf(.95,n-1)*se
 return dict(ci90_low=lo,ci90_high=hi,p_tost=p,verdict='equivalent' if p<.05 else ('different' if lo>0 or hi<0 else 'inconclusive'))

def paired(a,b,label,rows,metric):
 for d in ['cifar10','cifar100']:
  for (ma,mb) in label:
   diffs=[a[(d,ma,s)]-b[(d,mb,s)] for (dd,mm,s) in a if dd==d and mm==ma and (d,mb,s) in b]
   if len(diffs)>1:rows.append(dict(metric=metric,dataset=d,a=ma,b=mb,**tstats(diffs),**tost(diffs)))

def macs(root):
 import depth_memory_experiment as e;e.load_dependencies();sys.path.insert(0,str(HERE));import gate_eval as g
 out={}
 for f in sorted((root/'runs').glob('*/config.json')):
  c=json.loads(f.read_text());k=(c['blocks_per_stage'],c['method'])
  if k not in out:net=e.build_model(c).eval();out[k]=dict(blocks_per_stage=k[0],method=k[1],conv_linear_macs=g.total_macs(net,e.torch.zeros(1,3,32,32)),parameters=sum(p.numel() for p in net.parameters()))
 return list(out.values())

def main():
 dest=HERE/'summary';dest.mkdir(exist_ok=True);core=ROOT/'results_prev'
 for metric in ['test','validation']:
  rows=[]
  sdr=HERE/'results_sd'
  if (sdr/'runs').exists():
   sd=results(sdr,metric);base=results(core,metric)
   paired(sd,base,[(m,m) for m in ['resnet','memory_fixed','memory_learned']],rows,f'B full accuracy SD - core ({metric})')
   paired(sd,sd,[('memory_fixed','resnet'),('memory_learned','resnet')],rows,f'B full accuracy SD memory - SD resnet ({metric})')
  b3=HERE/'results_shallow_b3'
  if (b3/'runs').exists():
   sh=results(b3,metric);base=results(core,metric)
   paired(sh,sh,[('memory_fixed','resnet'),('memory_learned','resnet')],rows,f'C ResNet-20 memory - ResNet-20 resnet ({metric})')
   paired(sh,base,[('memory_fixed','resnet'),('memory_learned','resnet'),('resnet','resnet')],rows,f'C ResNet-20 x - ResNet-32 resnet ({metric})')
  write(dest/f'compare_{metric}.csv',rows)
 roots=[r for r in [HERE/'results_shallow_b3',core] if (r/'runs').exists()];write(dest/'macs.csv',[x for r in roots for x in macs(r)])
 # B retention: drop from full at each condition, SD vs core, paired by seed
 ga,gb=HERE/'results_gate'/'summary'/'runs.csv',HERE/'results_gate_sd'/'summary'/'runs.csv'
 if ga.exists() and gb.exists():
  def load(p):
   d={}
   for r in csv.DictReader(open(p)):
    if r.get('drop_pp'):d.setdefault((r['dataset'],r['method'],r['condition'].rsplit('_s',1)[0] if r['condition'].startswith('random_') else r['condition'],int(r['seed'])),[]).append(float(r['drop_pp']))
   return {k:statistics.mean(v) for k,v in d.items()}
  A,B=load(ga),load(gb);rows=[]
  for k in sorted({k[:3] for k in B}):
   diffs=[B[k+(s,)]-A[k+(s,)] for s in [0,4,42,56,104] if k+(s,) in A and k+(s,) in B]
   if len(diffs)>1 and k[2]!='full':rows.append(dict(dataset=k[0],method=k[1],condition=k[2],contrast='drop(SD) - drop(core)',**tstats(diffs)))
  write(dest/'B_retention_sd_vs_core.csv',rows)
 print('written',dest)
if __name__=='__main__':main()
