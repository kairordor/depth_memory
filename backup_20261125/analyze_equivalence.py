#!/usr/bin/env python3
"""Paired equivalence (TOST) tests on completed summaries; CPU only, never trains.
Each comparison pairs runs by seed. Equivalent at alpha means the (1-2*alpha) CI of the
mean paired delta lies inside [-margin, +margin] percentage points of test accuracy."""
import argparse,csv,math,statistics
from pathlib import Path
from scipy import stats
import depth_memory_experiment as e

def read(path):
 with Path(path).open() as f:return list(csv.DictReader(f))

def tost(deltas,margin,alpha):
 n=len(deltas);mean=statistics.mean(deltas);sd=statistics.stdev(deltas) if n>1 else float('nan');se=sd/math.sqrt(n)
 if not se>0:return dict(n=n,mean_delta_pp=mean,sd_pp=sd)
 t=stats.t(n-1);half=t.ppf(1-alpha)*se
 p_lower=1-t.cdf((mean+margin)/se);p_upper=t.cdf((mean-margin)/se);p_diff=2*(1-t.cdf(abs(mean)/se))
 p_tost=max(p_lower,p_upper)
 return dict(n=n,mean_delta_pp=mean,sd_pp=sd,ci_low_pp=mean-half,ci_high_pp=mean+half,p_tost=p_tost,p_difference=p_diff,
  verdict='equivalent' if p_tost<alpha else ('different' if p_diff<2*alpha else 'inconclusive'))

def compare(rows,key,variant_field,reference,value='test_accuracy'):
 # rows: dicts with seed, variant_field, value; key: fields that define one comparison cell.
 cells={}
 for r in rows:cells.setdefault(tuple(r[k] for k in key),{}).setdefault(r[variant_field],{})[r['seed']]=float(r[value])
 out=[]
 for cell,by in sorted(cells.items()):
  for ref_name,ref in reference(cell,by):
   for variant,vals in sorted(by.items()):
    if variant==ref_name:continue
    seeds=sorted(set(vals)&set(ref))
    if len(seeds)>1:out.append((dict(zip(key,cell)),variant,ref_name,[vals[s]-ref[s] for s in seeds]))
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--study',type=Path,default=Path('results'));p.add_argument('--replacements',type=Path,default=Path('replacement_results'))
 p.add_argument('--extra',type=Path,nargs='*',default=[],help='More core-format study roots (e.g. depth/pattern studies) compared with their own resnet')
 p.add_argument('--margin',type=float,default=.5,help='Equivalence margin, test-accuracy percentage points');p.add_argument('--alpha',type=float,default=.05)
 p.add_argument('--output',type=Path,default=Path('analysis/equivalence.csv'));a=p.parse_args()
 results=[]
 for root in [a.study,*a.extra]:
  path=root/'summary/runs.csv'
  if not path.exists():print('SKIP missing',path);continue
  rows=read(path)
  for r in rows:r['label']=r['method'] if r['method']!='memory_fixed' else f"memory_fixed_e{r['eta']}_b{r['beta']}"
  for cell,variant,ref,d in compare(rows,['dataset','batch_size'],'label',lambda cell,by:[('resnet',by['resnet'])] if 'resnet' in by else []):
   results.append(dict(study=str(root),**cell,fraction='',variant=variant,reference=ref,**tost(d,a.margin,a.alpha)))
 path=a.replacements/'summary/runs.csv'
 if path.exists():
  rows=read(path)
  controls={'resnet':'full_plain','memory_fixed':'full_fixed','memory_learned':'full_learned'}
  method={r['variant']:r['method'] for r in rows}
  full={(r['dataset'],r['seed'],r['variant']):float(r['test_accuracy']) for r in rows if float(r['fraction'])==0}
  for cell,variant,ref,d in compare([r for r in rows if float(r['fraction'])>0],['dataset','fraction'],'variant',lambda cell,by:[('linear_plain',by['linear_plain'])] if 'linear_plain' in by else []):
   results.append(dict(study=str(a.replacements),**cell,batch_size=128,variant=variant,reference=ref,**tost(d,a.margin,a.alpha)))
  # Cost of removal: each replacement against its own parent-family full control.
  for r0 in sorted({(r['dataset'],r['fraction'],r['variant']) for r in rows if float(r['fraction'])>0}):
   d=[float(r['test_accuracy'])-full[(r['dataset'],r['seed'],controls[method[r['variant']]])] for r in rows if (r['dataset'],r['fraction'],r['variant'])==r0 and (r['dataset'],r['seed'],controls[method[r['variant']]]) in full]
   if len(d)>1:results.append(dict(study=str(a.replacements),dataset=r0[0],fraction=r0[1],batch_size=128,variant=r0[2],reference=controls[method[r0[2]]],**tost(d,a.margin,a.alpha)))
 e.csv_write(a.output,[dict(r,margin_pp=a.margin,alpha=a.alpha) for r in results])
 print(f"margin ±{a.margin}pp, alpha {a.alpha} ({100-200*a.alpha:.0f}% CI); {len(results)} comparisons -> {a.output}")
 fmt='{study:<22} {dataset:<9} b{batch_size:<4} f{fraction:<5} {variant:<28} vs {reference:<13} n={n} Δ={mean_delta_pp:+.2f} CI[{ci_low_pp:+.2f},{ci_high_pp:+.2f}] {verdict}'
 for r in results:
  if 'verdict' in r:print(fmt.format(**{k:(v if v is not None else '') for k,v in r.items()}))
if __name__=='__main__':main()
