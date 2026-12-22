#!/usr/bin/env python3
"""Fine-tune fixed distributed replacements and matched full-network controls."""
import argparse,hashlib,json,os,sys,types,time,signal,collections,statistics
from pathlib import Path
import depth_memory_experiment as e
import evaluate_efficiency as eff
from runtime_support import install
ORIGINAL_BUILD=e.build_model
TRAIN_FORMULAS=dict(e.FORMULAS)
TRAIN_FORMULAS.update(replacement='At distributed eligible blocks: out=ReLU(A_l(x)+S_l); A_l is zero-initialized bias-free 1x1 conv. Memory-only uses A_l=0.',memory_only='Uses learnable-memory parent; fine-tunes all remaining weights and coefficients.',linear_plain='S_l=x; parent is standard ResNet.',linear_only='out=ReLU(A_l(x)), no shortcut; parent is standard ResNet; A_l identity-initialized so the starting function equals linear_plain at A_l=0.',schedule='30 fine-tuning epochs, LR .01 cosine, fresh SGD momentum; select best fine-tuning validation epoch; full controls receive identical budget.')

def code_hash():
 return hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes() for f in ['train_replacements.py','depth_memory_experiment.py','runtime_support.py','evaluate_efficiency.py'])).hexdigest()

def build_model(c):
 parent=e.tensor_load(c['parent_checkpoint'])
 if parent['config']!=c['parent_config']:raise RuntimeError('Parent config changed')
 if hashlib.sha256(Path(c['parent_checkpoint']).read_bytes()).hexdigest()!=c['parent_sha256']:raise RuntimeError('Parent checkpoint changed')
 net=ORIGINAL_BUILD(c['parent_config']);net.load_state_dict(parent['model'])
 eligible=[b.index for b in net.blocks if not b.entry];k=round(len(eligible)*c['replacement_fraction'])
 indices=[eligible[__import__('math').ceil(j*len(eligible)/k)-1] for j in range(1,k+1)] if k else []
 if indices!=c['replacement_blocks']:raise RuntimeError('Placement mismatch')
 def forward(self,x,mem,previous,intervention=None):
  eta,beta=self.coefficients();before=mem;after=None
  kind=intervention['kind'] if intervention and intervention['block'] in [-1,self.index] else None
  if c['variant']=='linear_only':s=e.torch.zeros_like(x)
  elif c['method']=='resnet':s=x
  else:
   if mem is None:mem=x
   if kind=='reset':mem=x
   elif kind=='shuffle':mem=mem.roll(1,0)
   before=mem;after=mem if kind=='freeze_write' else (1-eta)*mem+eta*x
   s=x if kind=='bypass_read' else (1-beta)*x+beta*(before if c.get('memory_read')=='previous' else after)
  r=self.linear(x) if hasattr(self,'linear') else e.torch.zeros_like(x)
  pre=r+s;out=e.F.relu(pre)
  return out,after,x,dict(block=self.index,stage=self.index//c['blocks_per_stage'],entry=False,x=x,r=r,s=s,pre=pre,out=out,mem_before=before,mem_after=after,eta=eta,beta=beta)
 for i in indices:
  b=net.blocks[i];width=b.conv1.in_channels
  for name in ['conv1','bn1','conv2','bn2']:delattr(b,name)
  if c['variant']!='memory_only':
   b.linear=e.nn.Conv2d(width,width,1,bias=False)
   # Without a shortcut, zero A_l gives ReLU(0): no output and no gradient.
   if c['variant']=='linear_only':e.nn.init.dirac_(b.linear.weight)
   else:e.nn.init.zeros_(b.linear.weight)
  b.forward=types.MethodType(forward,b)
 return net

def plan(a):
 # The agreed default protocol, reconstructed from recorded original settings.
 settings=json.loads((a.study/'study.json').read_text());pa=e.args_parser().parse_args([])
 for key,value in settings.items():
  if hasattr(pa,key):setattr(pa,key,value)
 pa.suite='core';parents=e.make_plan(pa)
 missing=eff.ready(a.study,parents)
 specs=[('memory_only','memory_learned',.25),('memory_only','memory_learned',.5),('linear_plain','resnet',.25),('linear_plain','resnet',.5),('linear_only','resnet',.25),('linear_only','resnet',.5),('linear_fixed','memory_fixed',.25),('linear_fixed','memory_fixed',.5),('linear_learned','memory_learned',.25),('linear_learned','memory_learned',.5),('full_plain','resnet',0),('full_fixed','memory_fixed',0),('full_learned','memory_learned',0)]
 out=[]
 for parent in parents:
  if parent['batch_size']!=128 or parent['method'] not in ['resnet','memory_fixed','memory_learned']:continue
  for variant,method,fraction in specs:
   if method!=parent['method']:continue
   checkpoint=(a.study/'runs'/parent['run_id']/'best.pt').resolve()
   c=e.run_config(e.scientific_config(a),method,dataset=parent['dataset'],batch_size=128,seed=parent['seed'],eta=parent['eta'],beta=parent['beta'],variant=variant,replacement_fraction=fraction,parent_config=parent,parent_checkpoint=str(checkpoint),parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.exists() else 'PENDING',initialization='parent best-validation; identity 1x1; reset optimizer' if variant=='linear_only' else 'parent best-validation; zero 1x1; reset optimizer')
   n=c['blocks_per_stage'];eligible=[i for i in range(3*n) if i%n];k=round(len(eligible)*fraction)
   c['replacement_blocks']=[eligible[__import__('math').ceil(j*len(eligible)/k)-1] for j in range(1,k+1)] if k else []
   c['run_id']=f"{parent['dataset']}_{variant}_r{fraction}_s{parent['seed']}_{e.digest(c)[:12]}";out.append(c)
 return out,missing

def summarize(root):
 rows=[]
 for p in sorted((root/'runs').glob('*/result.json')):
  r=json.loads(p.read_text());c=r['config']
  rows.append(dict(run_id=c['run_id'],dataset=c['dataset'],seed=c['seed'],variant=c['variant'],method=c['method'],fraction=c['replacement_fraction'],test_accuracy=r['test']['accuracy'],validation_accuracy=r['validation']['accuracy'],selected_epoch=r['selected_epoch']))
 e.csv_write(root/'summary/runs.csv',rows);groups=collections.defaultdict(list)
 for r in rows:groups[(r['dataset'],r['variant'],r['fraction'])].append(r)
 rr=[]
 for key,group in sorted(groups.items()):
  row=dict(zip(['dataset','variant','fraction'],key));row['n_seeds']=len(group)
  for metric in ['test_accuracy','validation_accuracy']:
   vals=[r[metric] for r in group];row[metric+'_mean']=statistics.mean(vals);row[metric+'_sample_sd']=statistics.stdev(vals) if len(vals)>1 else None
  rr.append(row)
 e.csv_write(root/'summary/groups.csv',rr)
 lookup={(r['dataset'],r['seed'],r['variant'],r['fraction']):r for r in rows};pairs=[]
 controls={'resnet':'full_plain','memory_fixed':'full_fixed','memory_learned':'full_learned'}
 for r in rows:
  if r['fraction']==0:continue
  base=lookup.get((r['dataset'],r['seed'],controls[r['method']],0));linear=lookup.get((r['dataset'],r['seed'],'linear_plain',r['fraction']))
  pairs.append(dict(r,delta_vs_full_control_pp=r['test_accuracy']-base['test_accuracy'] if base else None,delta_vs_linear_plain_pp=r['test_accuracy']-linear['test_accuracy'] if linear else None))
 e.csv_write(root/'summary/paired_accuracy.csv',pairs)
 print('Replacement completed',len(rows),flush=True)

def parser():
 p=e.args_parser();p.set_defaults(suite='core',epochs=30,lr=.01,batches=[128],workers=0,output=Path('replacement_results'),data=Path('/home/jem/jem/data'),resume=True)
 p.add_argument('--study',type=Path,default=Path('results'));return p

def main():
 a=parser().parse_args()
 if a.summarize:summarize(a.output);return
 if a.workers!=0 or a.epochs<1:raise SystemExit('Use workers=0 and positive epochs')
 settings=json.loads((a.study/'study.json').read_text())
 # Inherit architecture/split, not the parent training schedule.
 for key in ['blocks_per_stage','width','val_size','split_seed']:setattr(a,key,settings[key])
 a.memory_read=settings.get('memory_read','updated')
 planned,missing=plan(a)
 if not a.run:
  e.atomic_json(a.output/'plan.json',dict(runs=planned,formulas=TRAIN_FORMULAS))
  print(json.dumps(dict(runs=len(planned),core_unfinished=len(missing),counts=dict(collections.Counter(c['variant'] for c in planned))),indent=2));return
 if missing:raise SystemExit(f'Core incomplete: {len(missing)}/150; replacements will not start')
 import fcntl
 a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 parentlock=(a.study/'.study.lock').open('a+');fcntl.flock(parentlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 e.atomic_json(a.output/'plan.json',dict(runs=planned,formulas=TRAIN_FORMULAS))
 install();e.load_dependencies();e.source_hash=code_hash;e.build_model=build_model;e.FORMULAS=TRAIN_FORMULAS
 device=e.torch.device(('cuda' if e.torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
 def stop(sig,frame):e.STOP=True;print('Stop requested; preserve latest checkpoint',flush=True)
 signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
 cache={};count=0
 # Matched full controls first, then replacements.
 planned.sort(key=lambda c:(c['replacement_fraction']!=0,c['dataset'],c['seed'],c['variant'],c['replacement_fraction']))
 for c in planned:
  status=a.output/'runs'/c['run_id']/'status.json'
  if status.exists() and json.loads(status.read_text())['state']=='completed':continue
  if a.max_runs and count>=a.max_runs:break
  if c['dataset'] not in cache:cache[c['dataset']]=e.datasets(a,c['dataset'])
  try:e.training_run(c,a,cache[c['dataset']],device)
  except InterruptedError:raise SystemExit(130)
  count+=1;summarize(a.output)
  if e.STOP:raise SystemExit(130)
 summarize(a.output)
 if any(not (a.output/'runs'/c['run_id']/'result.json').exists() for c in planned):raise SystemExit('Replacement study incomplete; resume before final benchmarking')
if __name__=='__main__':main()
