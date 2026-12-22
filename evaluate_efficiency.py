#!/usr/bin/env python3
"""Post-training branch-skipping evaluation. Does not edit or retrain checkpoints."""
import argparse, collections, json, math, os, statistics, time, types
from pathlib import Path
import depth_memory_experiment as e

def full_plan(root):
 settings=json.loads((root/'study.json').read_text())
 a=e.args_parser().parse_args([])
 for k,v in settings.items():
  if hasattr(a,k):setattr(a,k,v)
 a.suite='staged'
 return e.make_plan(a)

def ready(root,plan):
 missing=[]
 for c in plan:
  r=root/'runs'/c['run_id']
  if not (r/'status.json').exists() or json.loads((r/'status.json').read_text()).get('state')!='completed' or not (r/'best.pt').exists() or not (r/'result.json').exists():missing.append(c['run_id'])
 return missing

def selected(c):
 return c['method'] in ['resnet','two_skip','memory_learned'] or (c['method']=='memory_fixed' and c['eta']==.5 and c['beta']==.5)

def skip_blocks(model,method,fraction,pattern="late"):
 if pattern not in ["late","distributed","none"]:raise ValueError("Unknown skip pattern")
 eligible=[b.index for b in model.blocks if not b.entry]
 count=math.floor(len(eligible)*fraction+.5)
 if pattern=="none" and count:raise ValueError("none requires zero skipping")
 indices=(eligible[-count:] if pattern=="late" else [eligible[math.ceil(j*len(eligible)/count)-1] for j in range(1,count+1)]) if count else []
 def forward(self,x,mem,previous,intervention=None):
  eta,beta=self.coefficients();after=None
  if method=='resnet':s=x
  elif method=='two_skip':s=x if previous is None else .5*(x+previous)
  else:
   if mem is None:mem=x
   after=(1-eta)*mem+eta*x;s=(1-beta)*x+beta*after
  # Neither convolution nor its batch norm is called at a skipped block.
  out=e.F.relu(s)
  rec=dict(block=self.index,entry=False,x=x,r=None,s=s,pre=s,out=out,mem_before=mem,mem_after=after,eta=eta,beta=beta)
  return out,after,x,rec
 for i in indices:model.blocks[i].forward=types.MethodType(forward,model.blocks[i])
 return indices

def macs(model,x):
 total=[0];handles=[]
 def hook(m,inputs,out):
  if isinstance(m,e.nn.Conv2d):total[0]+=out.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1]
  elif isinstance(m,e.nn.Linear):total[0]+=out.numel()*m.in_features
 for m in model.modules():
  if isinstance(m,(e.nn.Conv2d,e.nn.Linear)):handles.append(m.register_forward_hook(hook))
 try:
  with e.torch.inference_mode():model(x)
 finally:
  for h in handles:h.remove()
 return total[0]//len(x)

def bench(model,x,device,warmup,repeats):
 def sync():
  if device.type=='cuda':e.torch.cuda.synchronize(device)
 with e.torch.inference_mode():
  for _ in range(warmup):model(x)
  sync()
  if device.type=='cuda':e.torch.cuda.reset_peak_memory_stats(device);base=e.torch.cuda.memory_allocated(device)
  timings=[]
  for _ in range(repeats):
   sync();start=time.perf_counter();model(x);sync();timings.append((time.perf_counter()-start)*1000)
  ordered=sorted(timings)
  return dict(latency_ms_median=statistics.median(timings),latency_ms_mean=statistics.mean(timings),latency_ms_p95=ordered[math.ceil(.95*len(ordered))-1],throughput_images_per_second=len(x)*1000/statistics.median(timings),latency_ms_samples=timings,peak_cuda_allocated_bytes=e.torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,extra_cuda_allocated_bytes=e.torch.cuda.max_memory_allocated(device)-base if device.type=='cuda' else None)

def summarize(dest):
 results=[json.loads(p.read_text()) for p in dest.glob('runs/*/result.json')];rows=[]
 for result in results:
  c=result['config'];baseline={r['inference_batch']:r for r in result['conditions'] if r['skip_fraction']==0}
  for r in result['conditions']:
   b=baseline[r['inference_batch']]
   rows.append(dict(run_id=c['run_id'],dataset=c['dataset'],method=c['method'],train_batch=c['batch_size'],seed=c['seed'],pattern=r['pattern'],skip_fraction=r['skip_fraction'],skipped_blocks=','.join(map(str,r['skipped_blocks'])),inference_batch=r['inference_batch'],accuracy=r['accuracy'],accuracy_delta_pp=r['accuracy']-b['accuracy'],latency_ms_median=r['latency_ms_median'],speedup=b['latency_ms_median']/r['latency_ms_median'],conv_linear_macs=r['conv_linear_macs'],peak_cuda_allocated_bytes=r['peak_cuda_allocated_bytes'],extra_cuda_allocated_bytes=r['extra_cuda_allocated_bytes']))
 e.csv_write(dest/'conditions.csv',rows);groups=collections.defaultdict(list)
 keys=['dataset','method','train_batch','pattern','skip_fraction','inference_batch']
 for r in rows:groups[tuple(r[k] for k in keys)].append(r)
 grouped=[]
 for key,rr in sorted(groups.items()):
  out=dict(zip(keys,key));out['n_seeds']=len(rr)
  for metric in ['accuracy','accuracy_delta_pp','latency_ms_median','speedup','conv_linear_macs']:
   vv=[r[metric] for r in rr];out[metric+'_mean']=statistics.mean(vv);out[metric+'_sample_sd']=statistics.stdev(vv) if len(vv)>1 else None
  grouped.append(out)
 e.csv_write(dest/'groups.csv',grouped)
 refs={(r['dataset'],r['train_batch'],r['seed'],r['pattern'],r['skip_fraction'],r['inference_batch']):r for r in rows if r['method']=='resnet'}
 pairs=[]
 for r in rows:
  ref=refs.get((r['dataset'],r['train_batch'],r['seed'],r['pattern'],r['skip_fraction'],r['inference_batch']))
  if ref and r['method']!='resnet':pairs.append(dict(r,accuracy_vs_resnet_pp=r['accuracy']-ref['accuracy'],retention_advantage_pp=r['accuracy_delta_pp']-ref['accuracy_delta_pp'],latency_ratio_to_resnet=r['latency_ms_median']/ref['latency_ms_median']))
 e.csv_write(dest/'paired_vs_resnet.csv',pairs)
 late={(r['run_id'],r['skip_fraction'],r['inference_batch']):r for r in rows if r['pattern']=='late'}
 placement=[]
 for r in rows:
  if r['pattern']!='distributed':continue
  ref=late[(r['run_id'],r['skip_fraction'],r['inference_batch'])]
  placement.append(dict(r,accuracy_distributed_minus_late_pp=r['accuracy']-ref['accuracy'],latency_distributed_over_late=r['latency_ms_median']/ref['latency_ms_median'],macs_distributed_minus_late=r['conv_linear_macs']-ref['conv_linear_macs']))
 e.csv_write(dest/'paired_distributed_vs_late.csv',placement)
 if grouped:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  for dataset,trainbatch,inferbatch in sorted({(r['dataset'],r['train_batch'],r['inference_batch']) for r in grouped}):
   fig,axes=plt.subplots(1,2,figsize=(11,4))
   rr=[r for r in grouped if (r['dataset'],r['train_batch'],r['inference_batch'])==(dataset,trainbatch,inferbatch)]
   for method in sorted({r['method'] for r in rr}):
    for pattern,style in [('late','-'),('distributed','--')]:
     mm=sorted([r for r in rr if r['method']==method and r['pattern'] in ['none',pattern]],key=lambda r:r['skip_fraction'])
     label=f'{method} / {pattern}'
     axes[0].errorbar([r['skip_fraction'] for r in mm],[r['accuracy_delta_pp_mean'] for r in mm],yerr=[r['accuracy_delta_pp_sample_sd'] or 0 for r in mm],marker='o',linestyle=style,label=label)
     axes[1].plot([r['latency_ms_median_mean'] for r in mm],[r['accuracy_mean'] for r in mm],marker='o',linestyle=style,label=label)
   axes[0].set(xlabel='Fraction of eligible residual branches skipped',ylabel='Accuracy change (pp; mean ± seed SD)');axes[1].set(xlabel='Median batch latency (ms; seed mean)',ylabel='Accuracy (%)');axes[1].legend(fontsize=7);fig.suptitle(f'{dataset}, train batch {trainbatch}, inference batch {inferbatch}');fig.tight_layout();fig.savefig(dest/f'{dataset}_train{trainbatch}_infer{inferbatch}.png',dpi=160);plt.close(fig)
 return rows

def evaluate_one(c,a,device,data):
 root=a.output/'runs'/c['run_id'];root.mkdir(parents=True,exist_ok=True)
 protocol=dict(fractions=[0,.25,.5],patterns=['none','late','distributed'],placement_rule='late: last k eligible; distributed: eligible[ceil(j*N/k)-1], j=1..k; stage entries never skipped',inference_batches=a.inference_batches,warmup=a.warmup,repeats=a.repeats,split=a.split,samples=a.samples,threads=e.torch.get_num_threads(),training_source_sha256=e.source_hash(),evaluation_source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
 path=root/'result.json'
 checkpoint_sha=__import__('hashlib').sha256((a.study/'runs'/c['run_id']/'best.pt').read_bytes()).hexdigest()
 if path.exists():
  old=json.loads(path.read_text())
  if old['protocol']!=protocol or old['checkpoint_sha256']!=checkpoint_sha:raise RuntimeError('Evaluation protocol changed; use another --output')
  return
 ck=e.tensor_load(a.study/'runs'/c['run_id']/'best.pt')
 if ck['config']!=c:raise RuntimeError('Checkpoint config mismatch')
 checkpoint_sha=__import__('hashlib').sha256((a.study/'runs'/c['run_id']/'best.pt').read_bytes()).hexdigest()
 conditions=[]
 for pattern,fraction in [("none",0),("late",.25),("late",.5),("distributed",.25),("distributed",.5)]:
  model=e.build_model(c).to(device);model.load_state_dict(ck['model']);model.eval();indices=skip_blocks(model,c['method'],fraction,pattern)
  score,preds=e.evaluate(model,e.loader(data,128,a.workers),device,True);e.csv_write(root/f'predictions_{pattern}_skip{fraction}.csv',preds)
  parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
  for batch in a.inference_batches:
   x=e.torch.stack([data[i%len(data)][0] for i in range(batch)]).to(device)
   row=dict(pattern=pattern,skip_fraction=fraction,skipped_blocks=indices,inference_batch=batch,**score,conv_linear_macs=macs(model,x),parameter_bytes=parameter_bytes,**bench(model,x,device,a.warmup,a.repeats));conditions.append(row)
   del x
  del model
  if device.type=='cuda':e.torch.cuda.empty_cache()
 e.atomic_json(path,dict(config=c,protocol=protocol,checkpoint_sha256=checkpoint_sha,selected_epoch=ck['epoch'],runtime=e.runtime(device),conditions=conditions));print('EFFICIENCY DONE',c['run_id'],flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,default=Path('results'));p.add_argument('--output',type=Path,default=Path('efficiency_results'));p.add_argument('--data',type=Path,default=Path('/home/jem/jem/data'));p.add_argument('--check-ready',action='store_true');p.add_argument('--allow-partial',action='store_true');p.add_argument('--split',choices=['test','validation'],default='test');p.add_argument('--samples',type=int,default=0);p.add_argument('--inference-batches',nargs='+',type=int,default=[1,32]);p.add_argument('--warmup',type=int,default=20);p.add_argument('--repeats',type=int,default=100);p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=1);p.add_argument('--device',default='auto');a=p.parse_args()
 if a.warmup<0 or a.repeats<1 or a.threads<1 or a.samples<0 or any(b<1 for b in a.inference_batches):p.error('Invalid benchmark settings')
 plan=full_plan(a.study);missing=ready(a.study,plan)
 if missing and not a.allow_partial:raise SystemExit(f'Phase 1 incomplete: {len(missing)}/{len(plan)} runs missing/unfinished. Phase 2 has not started.')
 if a.check_ready:print('Phase 1 complete' if not missing else 'Partial evaluation explicitly enabled');return
 os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');e.load_dependencies();e.torch.set_num_threads(a.threads);e.seed_all(123)
 device=e.torch.device(('cuda' if e.torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
 a.output.mkdir(parents=True,exist_ok=True)
 import fcntl
 lock=(a.output/'.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # Refuse to benchmark while the original training runner owns its study lock.
 training_lock=(a.study/'.study.lock').open('a+');fcntl.flock(training_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cache={}
 for c in plan:
  if c['run_id'] in missing or not selected(c):continue
  name=c['dataset']
  if name not in cache:
   cls=e.tv.datasets.CIFAR10 if name=='cifar10' else e.tv.datasets.CIFAR100
   raw=cls(str(a.data),train=a.split=='validation',download=False)
   ids=json.loads((a.study/'splits'/f'{name}.json').read_text())['validation_indices'] if a.split=='validation' else list(range(len(raw)))
   if a.samples:ids=ids[:a.samples]
   cache[name]=e.ImageSubset(raw,ids,name)
  evaluate_one(c,a,device,cache[name]);summarize(a.output)
 summarize(a.output)
if __name__=='__main__':main()
