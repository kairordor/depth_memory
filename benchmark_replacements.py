#!/usr/bin/env python3
"""Benchmark trained replacement checkpoints, never apply new skip interventions."""
import argparse,hashlib,json,statistics,collections,os
from pathlib import Path
import depth_memory_experiment as e
import evaluate_efficiency as eff
import train_replacements as tr

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('replacement_results'));p.add_argument('--device',default='auto');p.add_argument('--repeats',type=int,default=100);p.add_argument('--warmup',type=int,default=20)
 p.add_argument('--tag',default='',help='Write benchmark_TAG.json and summary/TAG/; use for a fresh re-benchmark, e.g. on an idle GPU');a=p.parse_args()
 suffix=f'_{a.tag}' if a.tag else '';summary=a.output/'summary'/a.tag if a.tag else a.output/'summary'
 if a.repeats<1 or a.warmup<0:p.error('Invalid timing settings')
 plan=json.loads((a.output/'plan.json').read_text())['runs']
 if any(not (a.output/'runs'/c['run_id']/'result.json').exists() for c in plan):raise SystemExit('Finish all replacement/control runs before final benchmarking')
 os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');e.load_dependencies();e.torch.set_num_threads(1)
 device=e.torch.device(('cuda' if e.torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
 import fcntl
 lock=(a.output/'.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rows=[]
 protocol=dict(repeats=a.repeats,warmup=a.warmup,inference_batches=[1,32],input='fixed random normal tensors; model-only timing',training_source=tr.code_hash(),benchmark_source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device=str(device))
 for c in plan:
  run=a.output/'runs'/c['run_id'];path=run/f'benchmark{suffix}.json';sha=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
  if path.exists():
   saved=json.loads(path.read_text())
   if saved['protocol']!=protocol or saved['checkpoint_sha256']!=sha:raise RuntimeError('Existing benchmark protocol/checkpoint differs; preserve old benchmark before rerunning')
   rows.extend(saved['conditions']);continue
  ck=e.tensor_load(run/'best.pt');model=tr.build_model(c).to(device);model.load_state_dict(ck['model']);model.eval();result=json.loads((run/'result.json').read_text());conditions=[]
  for batch in [1,32]:
   x=e.torch.randn(batch,3,32,32,generator=e.torch.Generator().manual_seed(2026)).to(device)
   conditions.append(dict(run_id=c['run_id'],dataset=c['dataset'],variant=c['variant'],fraction=c['replacement_fraction'],seed=c['seed'],inference_batch=batch,test_accuracy=result['test']['accuracy'],parameters=sum(p.numel() for p in model.parameters()),conv_linear_macs=eff.macs(model,x),**eff.bench(model,x,device,a.warmup,a.repeats)))
   del x
  e.atomic_json(path,dict(protocol=protocol,checkpoint_sha256=sha,runtime=e.runtime(device),conditions=conditions));rows.extend(conditions);del model
  if device.type=='cuda':e.torch.cuda.empty_cache()
  print('BENCHMARK DONE',c['run_id'],flush=True)
 export=[{k:v for k,v in r.items() if k!='latency_ms_samples'} for r in rows];e.csv_write(summary/'cost_accuracy.csv',export)
 groups=collections.defaultdict(list)
 for r in rows:groups[(r['dataset'],r['variant'],r['fraction'],r['inference_batch'])].append(r)
 grouped=[]
 for key,rr in sorted(groups.items()):
  out=dict(zip(['dataset','variant','fraction','inference_batch'],key));out['n_seeds']=len(rr)
  for metric in ['test_accuracy','latency_ms_median','conv_linear_macs','parameters','peak_cuda_allocated_bytes']:
   values=[r[metric] for r in rr if r[metric] is not None];out[metric+'_mean']=statistics.mean(values) if values else None;out[metric+'_sample_sd']=statistics.stdev(values) if len(values)>1 else None
  grouped.append(out)
 e.csv_write(summary/'cost_accuracy_groups.csv',grouped)
 refs={(r['dataset'],r['seed'],r['fraction'],r['inference_batch']):r for r in rows if r['variant']=='linear_plain'}
 paired=[]
 for r in export:
  base=refs.get((r['dataset'],r['seed'],r['fraction'],r['inference_batch']))
  if base:paired.append(dict(r,accuracy_vs_linear_plain_pp=r['test_accuracy']-base['test_accuracy'],latency_ratio_to_linear_plain=r['latency_ms_median']/base['latency_ms_median']))
 e.csv_write(summary/'paired_cost_accuracy.csv',paired)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for dataset in sorted({r['dataset'] for r in grouped}):
  for batch in [1,32]:
   fig,ax=plt.subplots(figsize=(9,6))
   rr=[r for r in grouped if r['dataset']==dataset and r['inference_batch']==batch]
   for variant in sorted({r['variant'] for r in rr}):
    vv=sorted([r for r in rr if r['variant']==variant],key=lambda r:r['fraction'])
    ax.errorbar([r['latency_ms_median_mean'] for r in vv],[r['test_accuracy_mean'] for r in vv],yerr=[r['test_accuracy_sample_sd'] or 0 for r in vv],xerr=[r['latency_ms_median_sample_sd'] or 0 for r in vv],marker='o',label=variant)
    for r in vv:ax.annotate(f"{int(r['fraction']*100)}%",(r['latency_ms_median_mean'],r['test_accuracy_mean']),fontsize=7)
   ax.set(xlabel='Median model-only batch latency (ms; seed mean)',ylabel='Test accuracy (%; mean ± seed SD)',title=f'{dataset}, inference batch {batch}');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(summary/f'{dataset}_batch{batch}_tradeoff.png',dpi=160);plt.close(fig)
 print('Benchmarks and plots complete')
if __name__=='__main__':main()
