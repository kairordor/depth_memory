#!/usr/bin/env python3
"""Baseline (compute_v1, test 2): ConvNet-AIG (Veit & Belongie, ECCV 2018) gates on the unchanged ResNet-32 core recipe.
Imports depth_memory_experiment.py unchanged; only method 'resnet' is planned, with an 'aig' block added to the scientific config (new run IDs).
Gate per eligible block (stage entries always run): avgpool(x) -> FC(C,16) -> BN -> ReLU -> FC(16,2); train: Gumbel-softmax hard (straight-through, tau 1);
eval: argmax (deterministic). Skipped sample: out = ReLU(proj(x)) = ReLU(x). Loss = CE + LAMBDA * mean_l (mean_batch g_l - TARGET)^2 (training only).
Gate FC2 bias initialised to (0, +2) so gates start mostly open (~88%). Gate parameters use the ordinary SGD group (weight decay 5e-4).
Usage (from depth_memory_study/): compute_v1/aig_train.py --output compute_v1/results_aig --data /home/jem/jem/data --datasets cifar100 --seeds 0 4 42 --run"""
import hashlib,sys,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
import depth_memory_experiment as e
from runtime_support import install

TARGET=.7;LAMBDA=2.;HIDDEN=16;BIAS_OPEN=2.
ORIG_BUILD=e.build_model;ORIG_SCI=e.scientific_config;ORIG_PLAN=e.make_plan;CURRENT=[None]
e.FORMULAS['aig']=f'Eligible blocks: out = ReLU(g * r + x), g in {{0,1}} from gate(avgpool(x)); train Gumbel hard ST (tau 1), eval argmax; loss CE + {LAMBDA} * mean_l(mean g_l - {TARGET})^2'

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),HERE.parent/'depth_memory_experiment.py'])).hexdigest()
def scientific_config(a):return dict(ORIG_SCI(a),aig=dict(target=TARGET,loss_weight=LAMBDA,hidden=HIDDEN,gumbel_tau=1.,eval='argmax',bias_init=[0.,BIAS_OPEN]))
def make_plan(a):return [c for c in ORIG_PLAN(a) if c['method']=='resnet']

def build_model(c):
 net=ORIG_BUILD(c);nn=e.nn
 if c['method']!='resnet':raise ValueError('ConvNet-AIG baseline is defined on resnet only')
 for b in net.blocks:
  if b.entry:continue
  ch=b.conv1.in_channels;b.gate=nn.Sequential(nn.Linear(ch,HIDDEN),nn.BatchNorm1d(HIDDEN),nn.ReLU(),nn.Linear(HIDDEN,2))
  g=e.torch.Generator().manual_seed(int(hashlib.sha256(f"{c['seed']}:aig:{b.index}".encode()).hexdigest()[:12],16))
  with e.torch.no_grad():
   for m in [b.gate[0],b.gate[3]]:e.nn.init.normal_(m.weight,0,.1,generator=g);e.nn.init.zeros_(m.bias)
   b.gate[3].bias[1]=BIAS_OPEN
  def forward(self,x,mem,previous,intervention=None):
   r=self.bn2(self.conv2(e.F.relu(self.bn1(self.conv1(x)))));logit=self.gate(x.mean((2,3)))
   g=e.F.gumbel_softmax(logit,tau=1.,hard=True)[:,1] if self.training else (logit[:,1]>logit[:,0]).to(r.dtype)
   self.last_gate=g;s=self.proj(x);r=r*g[:,None,None,None];pre=r+s;out=e.F.relu(pre);eta,beta=self.coefficients()
   return out,None,x,dict(block=self.index,stage=self.index//c['blocks_per_stage'],entry=False,x=x,r=r,s=s,pre=pre,out=out,mem_before=None,mem_after=None,eta=eta,beta=beta)
  b.forward=types.MethodType(forward,b)
 orig_forward=net.forward
 def net_forward(self,x,capture=False,intervention=None):
  CURRENT[0]=self;return orig_forward(x,capture,intervention)
 net.forward=types.MethodType(net_forward,net)
 return net

def target_loss(net):
 gs=[b.last_gate.mean() for b in net.blocks if not b.entry];return sum((g-TARGET)**2 for g in gs)/len(gs)

class FProxy:
 """Delegates to torch.nn.functional; the training-loop call F.cross_entropy(z,y) (no kwargs, model in train mode) gets the AIG target loss added."""
 def __init__(s,F):s._F=F
 def __getattr__(s,k):return getattr(s._F,k)
 def cross_entropy(s,z,y,*args,**kw):
  l=s._F.cross_entropy(z,y,*args,**kw);net=CURRENT[0]
  if not args and not kw and net is not None and net.training:l=l+LAMBDA*target_loss(net)
  return l

def patch():
 e.build_model=build_model;e.scientific_config=scientific_config;e.make_plan=make_plan;e.source_hash=code_hash
 orig=e.load_dependencies
 def deps():orig();e.F=FProxy(e.F)
 e.load_dependencies=deps

def main():
 argv=sys.argv[1:]
 if '--output' not in argv:raise SystemExit('Pass --output (a new root)')
 if '--run' in argv:install()
 patch()
 for k,v in [('--datasets',['cifar100']),('--batches',['128']),('--seeds',['0','4','42'])]:
  if k not in argv:argv+=[k,*v]
 if '--run' in argv:argv+=['--resume','--workers','0']
 sys.argv=[sys.argv[0],'--suite','core',*argv];e.main()
if __name__=='__main__':main()
