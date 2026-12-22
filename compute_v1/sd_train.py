#!/usr/bin/env python3
"""Test 2 (compute_v1): train with per-sample stochastic depth, so skipping at inference is not a train/test mismatch.
Imports the unchanged depth_memory_experiment.py; only the eligible-block forward gets a drop-path mask in training mode.
Survival at the k-th of N eligible blocks: 1 - (k/N)(1 - p_L), p_L = .5 (Huang et al. 2016 linear rule). Inverted scaling: kept branches
x 1/survival in training, no scaling at evaluation. A dropped sample outputs ReLU(S_l): S_l = x (ResNet) or the memory shortcut; memory is still written.
Same protocol as core otherwise (100 ep, SGD .1 cosine, batch 128, best validation epoch, test at that epoch).
Usage (from depth_memory_study/): compute_v1/sd_train.py --output compute_v1/results_sd --data /home/jem/jem/data --run"""
import hashlib,sys,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
import depth_memory_experiment as e
from runtime_support import install

METHODS=['resnet','memory_fixed','memory_learned'];P_LAST=.5
ORIG_BUILD=e.build_model;ORIG_SCI=e.scientific_config;ORIG_PLAN=e.make_plan
e.FORMULAS['stochastic_depth']=f'Training only, eligible blocks: r_l <- r_l * b / s_l, b ~ Bernoulli(s_l) per sample, s_l = 1 - (k/N)(1 - {P_LAST}) for the k-th of N eligible blocks; evaluation uses r_l unscaled. Dropped sample: out = ReLU(S_l), memory still written.'

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),HERE.parent/'depth_memory_experiment.py'])).hexdigest()
def scientific_config(a):return dict(ORIG_SCI(a),stochastic_depth=dict(rule='linear over eligible blocks',last_survival=P_LAST,mask='per sample',scaling='inverted (train 1/s, eval none)'))
def make_plan(a):return [c for c in ORIG_PLAN(a) if c['method'] in METHODS]
def survivals(n):return [1-k/n*(1-P_LAST) for k in range(1,n+1)]

def build_model(c):
 net=ORIG_BUILD(c);eligible=[b for b in net.blocks if not b.entry]
 def forward(self,x,mem,previous,intervention=None):
  r=self.bn2(self.conv2(e.F.relu(self.bn1(self.conv1(x)))))
  if self.training:r=r*(e.torch.rand(x.shape[0],1,1,1,device=x.device)<self.survival).to(r.dtype)/self.survival
  eta,beta=self.coefficients();before=mem;after=None;method=c['method']
  kind=intervention['kind'] if intervention and intervention['block'] in [-1,self.index] else None
  if method=='resnet':s=self.proj(x)
  else:
   if mem is None:mem=x
   if kind=='reset':mem=x
   elif kind=='shuffle':mem=mem.roll(1,0)
   before=mem;after=mem if kind=='freeze_write' else (1-eta)*mem+eta*x
   s=x if kind=='bypass_read' else (1-beta)*x+beta*(before if c.get('memory_read')=='previous' else after)
  pre=r+s;out=e.F.relu(pre)
  return out,after,x,dict(block=self.index,stage=self.index//c['blocks_per_stage'],entry=False,x=x,r=r,s=s,pre=pre,out=out,mem_before=before,mem_after=after,eta=eta,beta=beta)
 for b,s in zip(eligible,survivals(len(eligible))):b.survival=s;b.forward=types.MethodType(forward,b)
 return net

def patch():e.build_model=build_model;e.scientific_config=scientific_config;e.make_plan=make_plan;e.source_hash=code_hash

def main():
 argv=sys.argv[1:]
 if '--output' not in argv:raise SystemExit('Pass --output (a new root)')
 patch()
 for k,v in [('--datasets',['cifar10','cifar100']),('--batches',['128']),('--memory-read',['previous'])]:
  if k not in argv:argv+=[k,*v]
 if '--run' in argv:install();argv+=['--resume','--workers','0']
 sys.argv=[sys.argv[0],'--suite','core',*argv];e.main()
if __name__=='__main__':main()
