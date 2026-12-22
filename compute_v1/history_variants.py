#!/usr/bin/env python3
"""Baselines (compute_v1, test 3): prior cross-depth history networks on the unchanged core recipe (default ResNet-20, blocks_per_stage 3).
Imports depth_memory_experiment.py unchanged; adds two methods (eligible blocks only; stage entries are ordinary ResNet blocks, history reset per stage):
 lm_resnet (Lu et al. 2018, LM-architecture): out = ReLU(F(x_l) + (1-k_l) x_l + k_l x_{l-1}); k_l one free scalar per block, init U[-0.1, 0]
   (per seed/block generator), no weight decay (stored as raw_beta, so coefficients.csv logs eta=1, beta=k). x_{l-1} after a stage entry = projected entry input.
   Equals our memory block with eta=1, read 'previous' and an unbounded beta.
 momentum (Sander et al. 2021, Momentum ResNet): v_l = GAMMA v_{l-1} + (1-GAMMA) F(x_l); out = ReLU(x_l + v_l); v = 0 at each stage start; GAMMA = 0.9.
Usage (from depth_memory_study/): compute_v1/history_variants.py --blocks-per-stage 3 --output compute_v1/results_hist_b3 --data /home/jem/jem/data --run"""
import hashlib,sys,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
import depth_memory_experiment as e
from runtime_support import install

METHODS=['lm_resnet','momentum'];GAMMA=.9;K_INIT=(-.1,0.)
ORIG_BUILD=e.build_model;ORIG_SCI=e.scientific_config;ORIG_PLAN=e.make_plan
e.FORMULAS['lm_resnet']=f'out = ReLU(F(x_l) + (1-k_l) x_l + k_l x_(l-1)), k_l free scalar, init U{list(K_INIT)}'
e.FORMULAS['momentum']=f'v_l = {GAMMA} v_(l-1) + {1-GAMMA:.1f} F(x_l); out = ReLU(x_l + v_l); v reset to 0 per stage'

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),HERE.parent/'depth_memory_experiment.py'])).hexdigest()
def scientific_config(a):return dict(ORIG_SCI(a),history_baselines=dict(lm_resnet=dict(k_init=list(K_INIT),k='unbounded, no weight decay'),momentum=dict(gamma=GAMMA,v0=0)))
def make_plan(a):
 out=[]
 for c in ORIG_PLAN(a):
  if c['method']!='resnet':continue
  for m in METHODS:
   d=e.run_config({k:v for k,v in c.items() if k not in ['run_id','method']},m);h=e.digest(d)[:12];d['run_id']=f"{d['dataset']}_{m}_b{d['batch_size']}_s{d['seed']}_{h}";out.append(d)
 return out

def build_model(c):
 net=ORIG_BUILD(c);m=c['method']
 if m not in METHODS:return net
 for b in net.blocks:
  if b.entry:continue
  if m=='lm_resnet':
   g=e.torch.Generator().manual_seed(int(hashlib.sha256(f"{c['seed']}:lm:{b.index}".encode()).hexdigest()[:12],16))
   b.raw_beta=e.nn.Parameter(K_INIT[0]+(K_INIT[1]-K_INIT[0])*e.torch.rand((),generator=g))
   b.coefficients=types.MethodType(lambda self:(e.torch.ones_like(self.raw_beta),self.raw_beta),b)
  def forward(self,x,mem,previous,intervention=None):
   r=self.bn2(self.conv2(e.F.relu(self.bn1(self.conv1(x)))));eta,beta=self.coefficients()
   if m=='lm_resnet':s=(1-beta)*x+beta*previous;pre=r+s;nxt=None;before=after=None
   else:before=mem;after=(GAMMA*mem if mem is not None else 0)+(1-GAMMA)*r;s=x;pre=x+after;r=after-(GAMMA*mem if mem is not None else 0);nxt=after
   out=e.F.relu(pre)
   return out,nxt,x,dict(block=self.index,stage=self.index//c['blocks_per_stage'],entry=False,x=x,r=r,s=s,pre=pre,out=out,mem_before=before,mem_after=after,eta=eta,beta=beta)
  b.forward=types.MethodType(forward,b)
 return net

def patch():e.build_model=build_model;e.scientific_config=scientific_config;e.make_plan=make_plan;e.source_hash=code_hash

def main():
 argv=sys.argv[1:]
 if '--output' not in argv or '--blocks-per-stage' not in argv:raise SystemExit('Pass --blocks-per-stage N and a new --output root')
 if '--run' in argv:install()
 patch()
 for k,v in [('--datasets',['cifar100']),('--batches',['128']),('--seeds',['0','4','42'])]:
  if k not in argv:argv+=[k,*v]
 if '--run' in argv:argv+=['--resume','--workers','0']
 sys.argv=[sys.argv[0],'--suite','core',*argv];e.main()
if __name__=='__main__':main()
