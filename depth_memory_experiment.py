#!/usr/bin/env python3
"""Depth-wise feature memory study. Python >=3.10; torch, torchvision, numpy.
No training starts without --run. --plan and --help require only the standard library.
Only load checkpoints created by this script in your trusted results directory.
"""
from __future__ import annotations
import argparse, contextlib, csv, hashlib, json, math, os, platform, random
import signal, statistics, sys, time, traceback
from pathlib import Path

VERSION = '1.0.0'
FORMULAS = {
 'plain': 'x_next = ReLU(F_l(x)); projection shortcuts are absent',
 'resnet': 'x_next = ReLU(F_l(x) + P_l(x))',
 'two_skip': 'x_next = ReLU(F_l(x) + (x + x_previous)/2); first block in each stage uses x only',
 'memory_update': 'M_l = (1-eta_l)*M_previous + eta_l*x_l',
 'memory_shortcut': 'S_l = (1-beta_l)*x_l + beta_l*M_l = x_l + beta_l*(M_l-x_l)',
 'memory_read': 'updated (default, all runs before Nov 25): S_l reads M_l as above, i.e. x_l + beta_l*(1-eta_l)*(M_previous-x_l). previous (--memory-read previous; configs carry memory_read): S_l = (1-beta_l)*x_l + beta_l*M_previous, read before the write; M_l still updated as above',
 'memory_output': 'x_next = ReLU(F_l(x_l) + S_l)',
 'learnable': 'eta_l = sigmoid(raw_eta_l); beta_l = tanh(raw_beta_l); separate scalars per eligible block',
 'beta_param': 'tanh (default, all runs before Dec 21): beta_l in (-1,1). sigmoid (--beta-param sigmoid; memory_learned configs carry beta_param): beta_l = sigmoid(raw_beta_l) in (0,1), S_l a convex mixture of x_l and memory, no extrapolation',
 'initialization': 'Stage-entry block uses standard projected skip; initialize memory/history with its projected input P_l(x), discarding previous-stage memory',
 'negative_beta': 'beta<0 extrapolates away from memory; NOT a convex mixture or guaranteed forgetting',
 'lifetime': 'Memory is per input and per forward pass, across depth only; never across images/batches.',
 'gradient': 'No detach in the trained memory path. Metrics are detached. Post-add ReLU gates derivatives.',
 'scope': 'Numerical attenuation/cancellation is not semantic forgetting. Correlation is not evidence of task usefulness.'
}
STOP = False

def args_parser():
 p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 mode=p.add_mutually_exclusive_group()
 mode.add_argument('--run',action='store_true'); mode.add_argument('--plan',action='store_true')
 mode.add_argument('--self-test',action='store_true'); mode.add_argument('--summarize',action='store_true')
 p.add_argument('--suite',choices=['core','sweep','staged','full'],default='staged')
 p.add_argument('--datasets',nargs='+',choices=['cifar10','cifar100'],default=['cifar10','cifar100'])
 p.add_argument('--seeds',nargs='+',type=int,default=[0,4,42,56,104])
 p.add_argument('--batches',nargs='+',type=int,default=[16,32,128])
 p.add_argument('--sweep-batch',type=int,default=128)
 p.add_argument('--etas',nargs='+',type=float,default=[.1,.3,.5,.7,.9])
 p.add_argument('--betas',nargs='+',type=float,default=[-.9,-.7,-.5,-.3,-.1,0,.1,.3,.5,.7,.9])
 p.add_argument('--memory-read',choices=['updated','previous'],default='updated',help='Memory the shortcut reads: updated M_l (original runs) or previous M_l-1')
 p.add_argument('--beta-param',choices=['tanh','sigmoid'],default='tanh',help='Learned beta = tanh(raw) in (-1,1) (original runs) or sigmoid(raw) in (0,1) (bounded, convex read)')
 p.add_argument('--eta-init',type=float,default=.5)
 p.add_argument('--beta-init',type=float,default=.1,help='Nonzero so eta can receive task gradients initially')
 p.add_argument('--epochs',type=int,default=100)
 p.add_argument('--blocks-per-stage',type=int,default=5,help='5 gives CIFAR ResNet-32; 10 gives 30 residual blocks / ResNet-62')
 p.add_argument('--width',type=int,default=16)
 p.add_argument('--lr',type=float,default=.1,help='Same LR across train batches by default; deliberate controlled comparison')
 p.add_argument('--momentum',type=float,default=.9)
 p.add_argument('--weight-decay',type=float,default=5e-4)
 p.add_argument('--val-size',type=int,default=5000)
 p.add_argument('--split-seed',type=int,default=20260929)
 p.add_argument('--eval-batch',type=int,default=128,help='Fixed across train batch sizes; BN uses running stats at evaluation')
 p.add_argument('--diagnostic-samples',type=int,default=512)
 p.add_argument('--diagnostic-every',type=int,default=10)
 p.add_argument('--gradient-samples',type=int,default=32)
 p.add_argument('--intervention-samples',type=int,default=1024)
 p.add_argument('--intervention-blocks',nargs='+',type=int,default=None,help='Zero-based eligible blocks; default early/middle/late')
 p.add_argument('--checkpoint-every',type=int,default=100,help='Training batches; SIGINT/SIGTERM also save at next safe batch boundary')
 p.add_argument('--workers',type=int,default=2)
 p.add_argument('--device',default='auto')
 p.add_argument('--output',type=Path,default=Path('results'))
 p.add_argument('--data',type=Path,default=Path('data'))
 p.add_argument('--download',action='store_true')
 p.add_argument('--resume',action='store_true')
 p.add_argument('--retry-failed',action='store_true')
 p.add_argument('--max-runs',type=int,default=0,help='Limit attempted runs, zero means unlimited')
 p.add_argument('--run-id',default=None,help='Run just this ID from plan.json')
 return p

def clean(v):
 if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)): return [clean(x) for x in v]
 if isinstance(v,Path): return str(v)
 if isinstance(v,float) and not math.isfinite(v): return None
 return v

def atomic_json(path,value):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+'.tmp'); tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)

def csv_write(path,rows):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 fields=list(dict.fromkeys(k for r in rows for k in r)); tmp=path.with_name(path.name+'.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(clean(rows))
 os.replace(tmp,path)

def digest(v): return hashlib.sha256(json.dumps(clean(v),sort_keys=True).encode()).hexdigest()
def source_hash(): return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def scientific_config(a):
 keys=['epochs','blocks_per_stage','width','lr','momentum','weight_decay','val_size','split_seed','eval_batch','diagnostic_samples','diagnostic_every','gradient_samples','intervention_samples','intervention_blocks']
 return dict(version=VERSION,**{k:getattr(a,k) for k in keys},augmentation='pad4/randomcrop32/hflip; sample+epoch deterministic',bn='running statistics; affine=True',schedule='cosine epoch schedule, no warmup, fixed LR across batches',precision='fp32, no AMP',optimizer='SGD; no weight decay on scalar memory parameters',validation='stratified fixed train/val split, highest validation accuracy; ties earlier',memory_stage_policy='reset to projected input of stage-entry block',**(dict(memory_read=a.memory_read) if a.memory_read!='updated' else {}),**(dict(beta_param=a.beta_param) if a.beta_param!='tanh' else {}))

def run_config(base,method,**kw):
 # memory_read only changes memory methods; dropping it elsewhere keeps their run IDs, so finished runs can be reused.
 c=dict(base,method=method,**kw)
 if not method.startswith('memory'):c.pop('memory_read',None)
 if method!='memory_learned':c.pop('beta_param',None)  # only learned beta is parametrised; keeps other run IDs
 return c

def make_plan(a):
 base=scientific_config(a); variants=[]
 core=[('plain',None,None),('resnet',None,None),('two_skip',None,None),('memory_fixed',.5,.5),('memory_learned',a.eta_init,a.beta_init)]
 if a.suite in ['core','staged','full']:
  for b in a.batches:
   variants.extend((b,*v) for v in core)
 if a.suite in ['sweep','staged','full']:
  for b in (a.batches if a.suite=='full' else [a.sweep_batch]):
   for beta in a.betas:
    # eta is unidentifiable at beta=0: run a single eta=.5 control.
    for eta in ([.5] if beta==0 else a.etas): variants.append((b,'memory_fixed',eta,beta))
 out=[]; seen=set()
 for dataset in a.datasets:
  for batch,method,eta,beta in variants:
   for seed in a.seeds:
    c=run_config(base,method,dataset=dataset,batch_size=batch,eta=eta,beta=beta,seed=seed)
    h=digest(c)[:12]
    if h in seen: continue
    seen.add(h); c['run_id']=f'{dataset}_{method}_b{batch}_s{seed}_{h}';out.append(c)
 if a.run_id: out=[c for c in out if c['run_id']==a.run_id]
 return out

def load_dependencies():
 global torch,nn,F,np,tv,TF
 import numpy as np
 import torch
 from torch import nn
 import torch.nn.functional as F
 import torchvision as tv
 import torchvision.transforms.functional as TF


def build_model(c):
 class Block(nn.Module):
  def __init__(self,cin,cout,stride,index,entry):
   super().__init__();self.index=index;self.entry=entry
   self.conv1=nn.Conv2d(cin,cout,3,stride,1,bias=False);self.bn1=nn.BatchNorm2d(cout)
   self.conv2=nn.Conv2d(cout,cout,3,1,1,bias=False);self.bn2=nn.BatchNorm2d(cout)
   self.proj=nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout)) if stride!=1 or cin!=cout else nn.Identity()
   if c['method']=='plain': self.proj=nn.Identity()  # no unused trainable projection
   if c['method']=='memory_learned' and not entry:
    self.raw_eta=nn.Parameter(torch.tensor(math.log(c['eta']/(1-c['eta']))))
    self.sig_beta=c.get('beta_param')=='sigmoid';self.raw_beta=nn.Parameter(torch.tensor(math.log(c['beta']/(1-c['beta'])) if self.sig_beta else math.atanh(c['beta'])))
   else:
    self.register_buffer('fixed_eta',torch.tensor(float(c['eta'] or 0)))
    self.register_buffer('fixed_beta',torch.tensor(float(c['beta'] or 0)))
  def coefficients(self):
   if hasattr(self,'raw_eta'):return self.raw_eta.sigmoid(),(self.raw_beta.sigmoid() if self.sig_beta else self.raw_beta.tanh())
   return self.fixed_eta,self.fixed_beta
  def forward(self,x,mem,previous,intervention=None):
   r=self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
   eta,beta=self.coefficients(); before=mem; after=None
   method=c['method']; eligible=not self.entry
   active=intervention and (intervention['block']==self.index or intervention['block']==-1)
   kind=intervention['kind'] if active else None
   if method=='plain': s=torch.zeros_like(r)
   elif not eligible or method=='resnet': s=self.proj(x)
   elif method=='two_skip': s=x if previous is None else .5*(x+previous)
   else:
    if mem is None: mem=x
    if kind=='reset': mem=x
    elif kind=='shuffle': mem=mem.roll(1,0)
    before=mem
    after=mem if kind=='freeze_write' else (1-eta)*mem+eta*x
    s=x if kind=='bypass_read' else (1-beta)*x+beta*(before if c.get('memory_read')=='previous' else after)
   pre=r+s;out=F.relu(pre)
   # Projected stage-entry input seeds the new stage in aligned coordinates.
   next_mem=s if self.entry and method.startswith('memory') else after
   next_previous=s if self.entry else x
   record=dict(block=self.index,stage=self.index//c['blocks_per_stage'],entry=self.entry,x=x,r=r,s=s,pre=pre,out=out,mem_before=before,mem_after=after,eta=eta,beta=beta)
   return out,next_mem,next_previous,record
 class Net(nn.Module):
  def __init__(self):
   super().__init__(); w=c['width'];self.stem=nn.Sequential(nn.Conv2d(3,w,3,1,1,bias=False),nn.BatchNorm2d(w),nn.ReLU())
   blocks=[];cin=w
   for stage in range(3):
    cout=w*(2**stage)
    for j in range(c['blocks_per_stage']):
     blocks.append(Block(cin,cout,2 if stage and j==0 else 1,len(blocks),j==0));cin=cout
   self.blocks=nn.ModuleList(blocks);self.fc=nn.Linear(cin,10 if c['dataset']=='cifar10' else 100)
  def forward(self,x,capture=False,intervention=None):
   x=self.stem(x);mem=None;previous=None;records=[]
   for b in self.blocks:
    if b.entry:mem=None;previous=None
    x,mem,previous,rec=b(x,mem,previous,intervention)
    if capture: records.append(rec)
   logits=self.fc(x.mean((2,3)))
   return (logits,records) if capture else logits
 net=Net()
 # Same backbone tensors across methods for each seed, independent of added scalars/projections.
 for name,module in net.named_modules():
  if isinstance(module,(nn.Conv2d,nn.Linear)):
   g=torch.Generator().manual_seed(int(hashlib.sha256(f"{c['seed']}:{name}".encode()).hexdigest()[:12],16))
   if isinstance(module,nn.Conv2d):nn.init.kaiming_normal_(module.weight,mode='fan_out',nonlinearity='relu',generator=g)
   else:nn.init.normal_(module.weight,0,.01,generator=g);nn.init.zeros_(module.bias)
 return net


def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.use_deterministic_algorithms(True)

def tensor_load(path,device='cpu'):return torch.load(path,map_location=device,weights_only=False)
def save_torch(path,value):
 tmp=Path(str(path)+'.tmp');torch.save(value,tmp);os.replace(tmp,path)
def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
def restore_rng(r):
 random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'])
 if r['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(r['cuda'])

class ImageSubset:
 def __init__(self,raw,indices,dataset,train=False,seed=0,epoch=0):
  self.raw=raw;self.indices=list(map(int,indices));self.train=train;self.seed=seed;self.epoch=epoch
  self.mean,self.std=((.4914,.4822,.4465),(.2470,.2435,.2616)) if dataset=='cifar10' else ((.5071,.4867,.4408),(.2675,.2565,.2761))
 def __len__(self):return len(self.indices)
 def __getitem__(self,i):
  ix=self.indices[i];im,y=self.raw[ix];x=TF.to_tensor(im)
  if self.train:
   g=torch.Generator().manual_seed((self.seed*1000003+self.epoch*10000019+ix*1009)%(2**63-1))
   x=F.pad(x,(4,4,4,4));top,left=torch.randint(0,9,(2,),generator=g).tolist();x=x[:,top:top+32,left:left+32]
   if torch.rand((),generator=g)<.5:x=x.flip(-1)
  return TF.normalize(x,self.mean,self.std),y,ix

def loader(ds,batch,workers,indices=None):
 return torch.utils.data.DataLoader(ds,batch_size=batch,shuffle=False,sampler=indices,num_workers=workers,pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(917),drop_last=False)

def datasets(a,name):
 cls=tv.datasets.CIFAR10 if name=='cifar10' else tv.datasets.CIFAR100
 raw=cls(str(a.data),train=True,download=a.download);test=cls(str(a.data),train=False,download=a.download)
 rng=np.random.default_rng(a.split_seed);targets=np.array(raw.targets);classes=np.unique(targets)
 if not 0<a.val_size<len(raw) or a.val_size%len(classes):raise ValueError('val-size must be positive, less than training size, divisible by number of classes')
 vi=[]
 for label in classes:vi.extend(rng.permutation(np.flatnonzero(targets==label))[:a.val_size//len(classes)].tolist())
 vi=np.array(vi);rng.shuffle(vi);mask=np.ones(len(raw),bool);mask[vi]=False;ti=np.flatnonzero(mask)
 splitpath=a.output/'splits'/f'{name}.json'; split=dict(dataset=name,seed=a.split_seed,train_indices=ti.tolist(),validation_indices=vi.tolist())
 if splitpath.exists() and json.loads(splitpath.read_text())!=split:raise ValueError('Existing split differs: use a new output directory')
 atomic_json(splitpath,split)
 return raw,test,ti,vi

def coeffs(model):
 rows=[]
 for b in model.blocks:
  if b.entry:continue
  eta,beta=b.coefficients();rows.append(dict(block=b.index,stage=b.index//(len(model.blocks)//3),eta=float(eta.detach()),beta=float(beta.detach()),learnable=hasattr(b,'raw_eta')))
 return rows

def norm(x):return x.float().flatten(1).norm(dim=1)
def cosine(x,y):
 a=x.float().flatten(1);b=y.float().flatten(1);den=a.norm(dim=1)*b.norm(dim=1);valid=den>1e-12
 return float(((a*b).sum(1)[valid]/den[valid]).mean()) if valid.any() else None

def cka(x,y):
 # Global pooled feature CKA across examples; NOT pixelwise CKA or semantic similarity.
 x=x.float().mean((2,3));y=y.float().mean((2,3));x=x-x.mean(0);y=y-y.mean(0)
 num=(x.T@y).square().sum();den=(x.T@x).square().sum().sqrt()*(y.T@y).square().sum().sqrt()
 return float(num/den) if den>1e-12 else None

def behavior(rec):
 x,r,s,out=rec['x'],rec['r'],rec['s'],rec['out'];row={k:rec[k] for k in ['block','stage','entry']}
 row.update(eta=float(rec['eta']),beta=float(rec['beta']))
 for name,t in [('input',x),('residual',r),('shortcut',s),('output',out)]:
  row[name+'_rms']=float(t.float().square().mean().sqrt());row[name+'_variance']=float(t.float().var(unbiased=False));row[name+'_mean']=float(t.float().mean())
 branch=r>0;merged=rec['pre']>0
 row.update(activation_added_fraction=float((~branch&merged).float().mean()),activation_removed_fraction=float((branch&~merged).float().mean()),active_retained_fraction=float((branch&merged).float().mean()),inactive_retained_fraction=float((~branch&~merged).float().mean()),output_zero_fraction=float((out==0).float().mean()),residual_shortcut_cosine=cosine(r,s))
 if s.shape==x.shape:row['shortcut_input_relative_change']=float((norm(s-x)/(norm(x)+1e-12)).mean())
 old,new=rec['mem_before'],rec['mem_after']
 if old is not None and new is not None:
  delta=new-old
  row.update(memory_old_rms=float(old.square().mean().sqrt()),memory_new_rms=float(new.square().mean().sqrt()),memory_input_cosine=cosine(new,x),memory_input_cka=cka(new,x),write_relative_norm=float((norm(delta)/(norm(old)+1e-12)).mean()),write_old_cosine=cosine(delta,old),memory_magnitude_decreased_fraction=float((new.abs()<old.abs()-1e-8).float().mean()),memory_magnitude_increased_fraction=float((new.abs()>old.abs()+1e-8).float().mean()),memory_sign_flip_fraction=float(((new*old)<0).float().mean()),memory_norm_ratio=float((norm(new)/(norm(old)+1e-12)).mean()))
 return row

def evaluate(model,dl,device,keep=False,intervention=None):
 model.eval();loss=correct=n=0;preds=[]
 with torch.no_grad():
  for x,y,ids in dl:
   x=x.to(device);y=y.to(device);z=model(x,intervention=intervention)
   if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite evaluation logits')
   losses=F.cross_entropy(z,y,reduction='none');p=z.argmax(1);loss+=float(losses.sum());correct+=int((p==y).sum());n+=len(y)
   if keep:
    probs=z.softmax(1)
    for j,ix in enumerate(ids.tolist()):preds.append(dict(index=ix,label=int(y[j]),prediction=int(p[j]),loss=float(losses[j]),true_probability=float(probs[j,y[j]])))
 return dict(loss=loss/n,accuracy=100*correct/n,n=n),preds

def diagnostics(model,ds,a,device,path):
 path.mkdir(parents=True,exist_ok=True);model.eval();rows=[]
 with torch.no_grad():
  for batch,(x,y,ids) in enumerate(loader(ds,a.eval_batch,a.workers)):
   _,records=model(x.to(device),capture=True)
   rows.extend(dict(batch=batch,n=len(y),**behavior(r)) for r in records)
 csv_write(path/'behavior_batches.csv',rows)
 agg=[]
 for block in sorted({r['block'] for r in rows}):
  rr=[r for r in rows if r['block']==block];o={'block':block}
  for key in rr[0]:
   if key in ['block','batch','n']:continue
   valid=[r for r in rr if isinstance(r.get(key),(float,int)) and r.get(key) is not None]
   o[key]=sum(r[key]*r['n'] for r in valid)/sum(r['n'] for r in valid) if valid else None
  agg.append(o)
 csv_write(path/'behavior_blocks.csv',agg)
 # One fixed validation batch, eval-mode BN, gradients of mean cross entropy.
 model.zero_grad(set_to_none=True)
 x,y,_=next(iter(loader(ds,min(a.gradient_samples,len(ds)),0)));z,rr=model(x.to(device),capture=True)
 for r in rr:
  for key in ['x','mem_before','mem_after']:
   t=r[key]
   if t is not None and t.requires_grad:t.retain_grad()
 F.cross_entropy(z,y.to(device)).backward();gr=[]
 for r in rr:
  row={'block':r['block'],'loss_reduction':'mean','n':len(y)}
  for key in ['x','mem_before','mem_after']:
   t=r[key];g=t.grad if t is not None and t.requires_grad else None
   row[key+'_gradient_rms']=float(g.square().mean().sqrt()) if g is not None else None
  b=model.blocks[r['block']]
  for key in ['raw_eta','raw_beta']:
   p=getattr(b,key,None);row[key+'_gradient']=float(p.grad) if p is not None and p.grad is not None else None
  gr.append(row)
 csv_write(path/'gradients.csv',gr);csv_write(path/'coefficients.csv',coeffs(model));model.zero_grad(set_to_none=True)


def interventions(model,ds,a,c,device,path):
 if not c['method'].startswith('memory'):return []
 path.mkdir(parents=True,exist_ok=True);dl=loader(ds,a.eval_batch,a.workers)
 baseline,bp=evaluate(model,dl,device,True);csv_write(path/'baseline_predictions.csv',bp)
 eligible=[b.index for b in model.blocks if not b.entry]
 blocks=a.intervention_blocks or [eligible[0],eligible[len(eligible)//2],eligible[-1]]
 if any(b not in eligible for b in blocks):raise ValueError('Intervention block must not be a stage-entry block')
 rows=[]
 for block in list(dict.fromkeys(blocks))+[-1]:
  for kind in ['bypass_read','reset','freeze_write','shuffle']:
   if STOP:raise InterruptedError('Stop requested during intervention evaluation; resume will repeat final evaluation')
   score,pp=evaluate(model,dl,device,True,dict(block=block,kind=kind));changed=sum(p['prediction']!=q['prediction'] for p,q in zip(pp,bp))
   rows.append(dict(block=block,kind=kind,**score,baseline_accuracy=baseline['accuracy'],baseline_loss=baseline['loss'],delta_accuracy_pp=score['accuracy']-baseline['accuracy'],delta_loss=score['loss']-baseline['loss'],prediction_change_fraction=changed/len(bp)))
   csv_write(path/f'{kind}_block{block}_predictions.csv',pp)
 csv_write(path/'effects.csv',rows)
 atomic_json(path/'interpretation.json',dict(scope='fixed held-out validation subset, not test; no retraining; paired per-example losses supplied',bypass_read='beta=0 at selected blocks; stored update still proceeds',reset='incoming memory replaced by current x; removes prior history and affects later states',freeze_write='eta=0 at selected blocks',shuffle='roll incoming memory across examples within fixed eval batches; distribution-shift control, not proof of semantic memory',all_blocks='block=-1 applies intervention at every eligible block',caution='beta=0/eta=1 controls should show null effects; interventions may create out-of-distribution states; positive/negative numerical updates are not semantic additions/retractions'))
 return rows


def runtime(device):
 return dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,torchvision=tv.__version__,numpy=np.__version__,device=str(device),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,source_sha256=source_hash(),argv=sys.argv)

def training_run(c,a,data,device):
 run=a.output/'runs'/c['run_id'];run.mkdir(parents=True,exist_ok=True);status=run/'status.json';ckpath=run/'latest.pt'
 if status.exists():
  s=json.loads(status.read_text())
  if s['state']=='completed': print('SKIP completed',c['run_id'],flush=True);return
  if s['state']=='failed' and not a.retry_failed:print('SKIP failed (use --retry-failed)',c['run_id'],flush=True);return
 if ckpath.exists() and not a.resume:raise RuntimeError('Checkpoint exists; use --resume')
 if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=c:raise RuntimeError('Run configuration mismatch')
 atomic_json(run/'config.json',c);atomic_json(run/'formulas.json',FORMULAS);atomic_json(run/'runtime.json',runtime(device))
 raw,test,ti,vi=data;val=ImageSubset(raw,vi,c['dataset']);diag=ImageSubset(raw,vi[:a.diagnostic_samples],c['dataset']);probe=ImageSubset(raw,vi[:a.intervention_samples],c['dataset'])
 seed_all(c['seed']);model=build_model(c).to(device)
 ordinary=[];scalar=[]
 for name,p in model.named_parameters(): (scalar if 'raw_eta' in name or 'raw_beta' in name else ordinary).append(p)
 groups=[dict(params=ordinary,weight_decay=a.weight_decay)]
 if scalar:groups.append(dict(params=scalar,weight_decay=0.))
 opt=torch.optim.SGD(groups,lr=a.lr,momentum=a.momentum)
 state=dict(epoch=0,next_batch=0,history=[],batch_rows=[],loss_sum=0.,correct=0,n=0,best_accuracy=-1.,best_epoch=None,elapsed=0.,epoch_train_seconds=0.)
 if ckpath.exists():
  ck=tensor_load(ckpath)
  if ck['config']!=c or ck['source_sha256']!=source_hash():raise RuntimeError('Checkpoint configuration/source mismatch; preserve old script or use new output')
  model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);state=ck['progress'];restore_rng(ck['rng'])
  for v in opt.state.values():
   for k,t in v.items():
    if torch.is_tensor(t):v[k]=t.to(device)
  print('RESUME',c['run_id'],'epoch',state['epoch']+1,'batch',state['next_batch'],flush=True)
 start=time.monotonic();base_elapsed=state['elapsed']
 def checkpoint():
  state['elapsed']=base_elapsed+time.monotonic()-start
  save_torch(ckpath,dict(config=c,source_sha256=source_hash(),model=model.state_dict(),optimizer=opt.state_dict(),progress=state,rng=rng_state()))
  atomic_json(status,dict(state='running',epoch=state['epoch'],next_batch=state['next_batch'],elapsed_seconds=state['elapsed']))
 try:
  atomic_json(run/'model.json',dict(parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),module=str(model),eligible_blocks=[b.index for b in model.blocks if not b.entry]))
  if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
  while state['epoch']<a.epochs:
   epoch=state['epoch'];lr=a.lr*.5*(1+math.cos(math.pi*epoch/a.epochs))
   for g in opt.param_groups:g['lr']=lr
   tr=ImageSubset(raw,ti,c['dataset'],True,c['seed'],epoch)
   permutation=torch.randperm(len(tr),generator=torch.Generator().manual_seed(c['seed']*100003+epoch)).tolist()
   offset=state['next_batch']*c['batch_size'];dl=loader(tr,c['batch_size'],a.workers,permutation[offset:]);model.train()
   for x,y,_ in dl:
    tick=time.monotonic();x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True);z=model(x);loss=F.cross_entropy(z,y)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    sq=sum(float(p.grad.detach().square().sum()) for p in model.parameters() if p.grad is not None);gn=math.sqrt(sq)
    if not math.isfinite(gn):raise FloatingPointError('Nonfinite gradient')
    opt.step();n=len(y);correct=int((z.argmax(1)==y).sum());seconds=time.monotonic()-tick
    state['batch_rows'].append(dict(epoch=epoch+1,batch=state['next_batch'],n=n,loss=float(loss),accuracy=100*correct/n,gradient_l2=gn,lr=lr,seconds=seconds))
    state['loss_sum']+=float(loss)*n;state['correct']+=correct;state['n']+=n;state['next_batch']+=1;state['epoch_train_seconds']+=seconds
    if state['next_batch']%a.checkpoint_every==0:checkpoint()
    if STOP:checkpoint();raise InterruptedError('Saved at batch boundary')
   # Save all training updates before potentially long validation/diagnostics.
   checkpoint()
   val_score,_=evaluate(model,loader(val,a.eval_batch,a.workers),device)
   if val_score['accuracy']>state['best_accuracy']:
    state['best_accuracy']=val_score['accuracy'];state['best_epoch']=epoch+1
    save_torch(run/'best.pt',dict(config=c,epoch=epoch+1,validation=val_score,model=model.state_dict()))
   ep=run/'epochs'/f'{epoch+1:04d}';ep.mkdir(parents=True,exist_ok=True)
   csv_write(ep/'training_batches.csv',state['batch_rows']);csv_write(ep/'coefficients.csv',coeffs(model))
   if (epoch+1)%a.diagnostic_every==0 or epoch==0 or epoch+1==a.epochs:diagnostics(model,diag,a,device,ep/'diagnostics')
   row=dict(epoch=epoch+1,train_loss=state['loss_sum']/state['n'],train_accuracy=100*state['correct']/state['n'],validation_loss=val_score['loss'],validation_accuracy=val_score['accuracy'],lr=lr,train_seconds=state['epoch_train_seconds'],best_epoch=state['best_epoch'],best_validation_accuracy=state['best_accuracy'])
   state['history'].append(row);csv_write(run/'history.csv',state['history']);atomic_json(ep/'metrics.json',row)
   print(c['run_id'],json.dumps(row),flush=True)
   state.update(epoch=epoch+1,next_batch=0,batch_rows=[],loss_sum=0.,correct=0,n=0,epoch_train_seconds=0.)
   checkpoint()
   if STOP:raise InterruptedError('Stopped after epoch')
  best=tensor_load(run/'best.pt');model.load_state_dict(best['model']);selected=run/'selected';selected.mkdir(exist_ok=True)
  # Hyperparameter selection uses validation only. Test labels are never used for coefficient/model selection.
  test_score,pred=evaluate(model,loader(ImageSubset(test,range(len(test)),c['dataset']),a.eval_batch,a.workers),device,True)
  csv_write(selected/'test_predictions.csv',pred);diagnostics(model,diag,a,device,selected/'diagnostics')
  effects=interventions(model,probe,a,c,device,selected/'interventions')
  result=dict(config=c,selected_epoch=best['epoch'],validation=best['validation'],test=test_score,final_validation=state['history'][-1],elapsed_seconds=base_elapsed+time.monotonic()-start,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,intervention_effects=effects)
  atomic_json(run/'result.json',result);atomic_json(status,dict(state='completed',selected_epoch=best['epoch'],test=test_score));print('DONE',c['run_id'],test_score,flush=True)
 except InterruptedError as e:
  atomic_json(status,dict(state='interrupted',message=str(e),epoch=state['epoch'],next_batch=state['next_batch']));raise
 except Exception as e:
  atomic_json(status,dict(state='failed',error=repr(e),traceback=traceback.format_exc(),resume_from='last valid latest.pt; failed/nonfinite state is not saved'))
  raise


def summary(root):
 runs=[];groups={}
 for p in sorted((root/'runs').glob('*/result.json')):
  r=json.loads(p.read_text());c=r['config'];row={k:c[k] for k in ['run_id','dataset','method','batch_size','seed','eta','beta']}
  row.update(test_accuracy=r['test']['accuracy'],test_loss=r['test']['loss'],validation_accuracy=r['validation']['accuracy'],selected_epoch=r['selected_epoch'],elapsed_seconds=r['elapsed_seconds']);runs.append(row)
  key=(c['dataset'],c['method'],c['batch_size'],c['eta'],c['beta']);groups.setdefault(key,[]).append(row)
 csv_write(root/'summary'/'runs.csv',runs);out=[]
 for k,rr in groups.items():
  row=dict(zip(['dataset','method','batch_size','eta','beta'],k));row.update(n=len(rr),seeds=','.join(str(r['seed']) for r in rr))
  for metric in ['test_accuracy','test_loss','validation_accuracy','elapsed_seconds']:
   vals=[r[metric] for r in rr];row[metric+'_mean']=statistics.mean(vals);row[metric+'_sample_sd']=statistics.stdev(vals) if len(vals)>1 else None
  out.append(row)
 csv_write(root/'summary'/'groups.csv',out)
 paired=[];lookup={(r['dataset'],r['batch_size'],r['seed']):r for r in runs if r['method']=='resnet'}
 for r in runs:
  b=lookup.get((r['dataset'],r['batch_size'],r['seed']))
  if b:paired.append(dict(r,paired_test_accuracy_delta_pp=r['test_accuracy']-b['test_accuracy'],paired_validation_accuracy_delta_pp=r['validation_accuracy']-b['validation_accuracy']))
 csv_write(root/'summary'/'paired_vs_resnet.csv',paired)
 # Recommend coefficients by mean validation accuracy, never by test accuracy.
 chosen=[]
 for dataset,batch in sorted({(r['dataset'],r['batch_size']) for r in out}):
  candidates=[r for r in out if r['dataset']==dataset and r['batch_size']==batch and r['method']=='memory_fixed']
  if candidates:
   maxn=max(r['n'] for r in candidates);pool=[r for r in candidates if r['n']==maxn]
   chosen.append(max(pool,key=lambda r:r['validation_accuracy_mean']))
 atomic_json(root/'summary'/'validation_selected_fixed.json',dict(note='Provisional until the planned sweep finishes; only candidates with the maximum completed seed count are compared. A final independent confirmation is recommended.',choices=chosen))
 print('Summary:',len(runs),'completed runs;',root/'summary',flush=True)


def self_test():
 import tempfile
 torch.set_num_threads(1);seed_all(7)
 c=dict(method='memory_fixed',eta=.3,beta=.5,width=4,blocks_per_stage=2,dataset='cifar10',seed=7)
 x=torch.randn(4,3,32,32);y=torch.tensor([1,2,3,4])
 base=build_model(dict(c,method='resnet',eta=None,beta=None)).eval()
 for setting in [dict(beta=0.),dict(eta=1.)]:
  m=build_model(dict(c,**setting)).eval();assert torch.allclose(base(x),m(x),atol=1e-6),'ResNet limiting case'
 m=build_model(c).eval();z,rr=m(x,capture=True)
 for r in rr:
  if r['mem_after'] is not None:
   assert torch.allclose(r['mem_after'],.7*r['mem_before']+.3*r['x'])
   assert torch.allclose(r['s'],.5*r['x']+.5*r['mem_after'])
   row=behavior(r);assert abs(sum(row[k] for k in ['activation_added_fraction','activation_removed_fraction','active_retained_fraction','inactive_retained_fraction'])-1)<1e-6
 # Previous read: S uses M_l-1; beta=0 is the only ResNet limit, and updated read equals previous read at beta*(1-eta).
 p=dict(c,memory_read='previous');assert torch.allclose(base(x),build_model(dict(p,beta=0.)).eval()(x),atol=1e-6),'ResNet limiting case (previous)'
 mp=build_model(p).eval();zp,rp=mp(x,capture=True)
 for r in rp:
  if r['mem_after'] is not None:
   assert torch.allclose(r['mem_after'],.7*r['mem_before']+.3*r['x']);assert torch.allclose(r['s'],.5*r['x']+.5*r['mem_before'])
 mu=build_model(dict(c,beta=.5/.7)).eval();mu.load_state_dict(mp.state_dict(),strict=False)
 for b in mu.blocks:
  if hasattr(b,'fixed_beta'):b.fixed_beta.fill_(.5/.7)
 assert torch.allclose(mu(x),zp,atol=1e-5),'updated read at beta/(1-eta) must equal previous read'
 for kind in ['reset','shuffle','freeze_write','bypass_read']:
  assert torch.isfinite(m(x,intervention=dict(kind=kind,block=-1))).all()
 learned=build_model(dict(c,method='memory_learned',beta=.1));F.cross_entropy(learned(x),y).backward()
 for b in learned.blocks:
  if not b.entry:assert b.raw_eta.grad is not None and b.raw_beta.grad is not None
 # Bounded read: sigmoid beta starts at beta_init, stays in (0,1), gets gradient d beta/d raw = beta(1-beta).
 sl=build_model(dict(c,method='memory_learned',beta=.1,beta_param='sigmoid',memory_read='previous'));F.cross_entropy(sl(x),y).backward()
 for b in sl.blocks:
  if not b.entry:e_,b_=b.coefficients();assert abs(float(b_)-.1)<1e-6 and b.raw_beta.grad is not None
 # Optimizer + RNG checkpoint must reproduce the exact next CPU training step.
 m.train();opt=torch.optim.SGD(m.parameters(),lr=.01,momentum=.9)
 def step(model,optimizer):
  optimizer.zero_grad();loss=F.cross_entropy(model(x),y);loss.backward();optimizer.step();return loss.detach()
 step(m,opt)
 with tempfile.TemporaryDirectory() as td:
  p=Path(td)/'state.pt';save_torch(p,dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=rng_state()))
  expected=step(m,opt);restored=build_model(c);o=torch.optim.SGD(restored.parameters(),lr=.01,momentum=.9);ck=tensor_load(p);restored.load_state_dict(ck['model']);o.load_state_dict(ck['optimizer']);restore_rng(ck['rng']);actual=step(restored,o)
  assert torch.equal(expected,actual)
  assert all(torch.equal(v,restored.state_dict()[k]) for k,v in m.state_dict().items())
 print('SELF-TEST PASS: formulas, ResNet limits, gradients, interventions, CPU checkpoint continuation')


def main():
 a=args_parser().parse_args()
 for v in a.etas:
  if not 0<=v<=1:raise SystemExit('eta must be in [0,1]')
 for v in a.betas:
  if not -1<=v<=1:raise SystemExit('beta must be in [-1,1]')
 if not 0<a.eta_init<1 or not (0 if a.beta_param=='sigmoid' else -1)<a.beta_init<1:raise SystemExit('Learnable initial coefficients must lie strictly inside bounds')
 for key in ['epochs','blocks_per_stage','width','eval_batch','diagnostic_samples','diagnostic_every','gradient_samples','intervention_samples','checkpoint_every']:
  if getattr(a,key)<1:raise SystemExit(key+' must be positive')
 if a.blocks_per_stage<2:raise SystemExit('At least two blocks per stage are required for memory')
 if any(b<1 for b in a.batches) or a.sweep_batch<1:raise SystemExit('Batch sizes must be positive')
 if a.summarize:summary(a.output);return
 if a.self_test:load_dependencies();self_test();return
 plan=make_plan(a)
 if not plan:raise SystemExit('No matching runs')
 a.output.mkdir(parents=True,exist_ok=True)
 if not a.run:
  atomic_json(a.output/'plan.json',dict(formulas=FORMULAS,runs=plan,run_count=len(plan)))
  from collections import Counter
  print(json.dumps(dict(run_count=len(plan),by_method=Counter(c['method'] for c in plan),epochs_each=a.epochs,plan=str(a.output/'plan.json')),indent=2));return
 # One writer per study root. Use separate roots for concurrent independent studies.
 import fcntl
 lock=(a.output/'.study.lock').open('a+')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('Another process owns this results directory')
 base=scientific_config(a);settings=a.output/'study.json'
 if settings.exists() and json.loads(settings.read_text())!=base:raise SystemExit('Scientific settings differ from existing study. Use another --output directory.')
 atomic_json(settings,base);atomic_json(a.output/'formulas.json',FORMULAS)
 invocation=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),argv=sys.argv,source_sha256=source_hash(),run_count=len(plan),run_ids=[c['run_id'] for c in plan])
 atomic_json(a.output/'invocations'/f'{time.time_ns()}.json',invocation)
 atomic_json(a.output/'plan.json',dict(formulas=FORMULAS,runs=plan,run_count=len(plan)))
 os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');load_dependencies()
 device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
 def handler(sig,frame):
  global STOP
  STOP=True;print('Stop requested; saving at next safe boundary. Do not send SIGKILL.',flush=True)
 signal.signal(signal.SIGINT,handler);signal.signal(signal.SIGTERM,handler)
 data_cache={};attempted=0;failures=0
 # Finish core references before exploring the fixed grid.
 plan.sort(key=lambda c:(c['method']=='memory_fixed' and (c['eta'],c['beta'])!=(.5,.5),a.datasets.index(c['dataset']),c['batch_size'],c['seed']))
 for c in plan:
  if STOP:break
  status=a.output/'runs'/c['run_id']/'status.json'
  if status.exists():
   s=json.loads(status.read_text())['state']
   if s=='completed' or (s=='failed' and not a.retry_failed):continue
  if a.max_runs and attempted>=a.max_runs:break
  attempted+=1
  # Data/setup errors are fatal, rather than recording hundreds of failed runs.
  if c['dataset'] not in data_cache:data_cache[c['dataset']]=datasets(a,c['dataset'])
  try:
   training_run(c,a,data_cache[c['dataset']],device)
  except InterruptedError:break
  except Exception:
   failures+=1;traceback.print_exc()
   if device.type=='cuda':torch.cuda.empty_cache()
  summary(a.output)
 summary(a.output)
 if failures:print(f'{failures} runs failed; inspect status.json and use --retry-failed --resume after resolving the cause.',flush=True)
 if STOP:sys.exit(130)
 if failures:sys.exit(1)

if __name__=='__main__':main()
