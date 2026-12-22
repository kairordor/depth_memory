#!/usr/bin/env python3
"""compute_v2: train ResNet-32 to be skipped the way it will be skipped at test time (jem's request, Dec 21).
compute_v1 showed: (1) untrained skipping is expensive; (2) stochastic depth (random drops) makes it cheap, but the history gate is then WORSE than random
(gate-sd, -5.6..-6.4 pp at p .25); (3) harm is concentrated in the last block of each stage. Fixes tested here, all with the unchanged depth_memory_experiment.py recipe:
 protected blocks : the last eligible block of every stage (4, 9, 14 for ResNet-32) is never dropped (structural rule; matches the lesion ranking of compute_v1)
 sdprot           : random per-image drops at the other 9 blocks, rate .3625, NO inverted scaling (train exactly as deployed) -> control
 gatesd           : drop the images whose EMA history score is in the lowest 25% of the batch at that block, plus random .15 of the rest (total .3625)
 modprot          : literature baseline (Mixture-of-Depths style): same protection and drop structure as gatesd, but the score is a LEARNED router
                    logit = w.avgpool(x)+b (zero init), and kept branches are multiplied by 2*sigmoid(logit) so the router gets gradient (MoD: r*f(x)+x)
 gatesd_smooth    : gatesd + smoothness penalty lambda*mean_l ||F_l(x_l)-F_{l-1}(x_{l-1})||^2/||x_l||^2 over consecutive unprotected blocks (lambda .1)
EMA score (identical to compute_v1 gate_eval): s_l = ||x_l - E_{l-1}|| / ||x_l||, E reset to the projected stage-entry input, E_l = E_{l-1}/2 + x_l/2.
A dropped image outputs ReLU(S_l) (memory, if any, still written). Evaluation mode never drops. Logged training loss includes the penalty.
Usage (from depth_memory_study/): compute_v2/skip_train.py --variant gatesd --output compute_v2/results_gatesd --data /home/jem/jem/data --run"""
import hashlib,sys,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
import depth_memory_experiment as e
from runtime_support import install

VARIANTS={'sdprot':dict(q_gate=0.,q_rand=.3625,smooth=0.),'gatesd':dict(q_gate=.25,q_rand=.15,smooth=0.),'gatesd_smooth':dict(q_gate=.25,q_rand=.15,smooth=.1),'modprot':dict(q_gate=.25,q_rand=.15,smooth=0.,router='MoD-style learned: logit=w.avgpool(x)+b, zero init, kept branch x 2*sigmoid(logit); drop lowest-logit 25% of batch + random .15')}
METHODS=['resnet'];EPS=1e-12;AUX={}
ORIG_BUILD=e.build_model;ORIG_SCI=e.scientific_config;ORIG_PLAN=e.make_plan;ORIG_DEPS=e.load_dependencies;V=None

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),ROOT/'depth_memory_experiment.py'])).hexdigest()
def protected(c,index):return index%c['blocks_per_stage']==c['blocks_per_stage']-1
def scientific_config(a):return dict(ORIG_SCI(a),skip_training=dict(variant=V,**VARIANTS[V],protected='last eligible block of each stage',scaling='none (train as deployed)',gate='ema: ||x-E||/||x||, E reset to projected entry input, E<-E/2+x/2; batch quantile in training',smooth_pairs='consecutive unprotected eligible blocks within a stage'))
def make_plan(a):return [c for c in ORIG_PLAN(a) if c['method'] in METHODS]
def rel(a,b):return a.flatten(1).norm(dim=1)/(b.flatten(1).norm(dim=1)+EPS)

class FProxy:
 """torch.nn.functional with cross_entropy adding the pending auxiliary (smoothness) loss of the last training forward, once."""
 def __init__(s,f):s._f=f
 def __getattr__(s,k):return getattr(s._f,k)
 def cross_entropy(s,z,y,*a,**k):
  out=s._f.cross_entropy(z,y,*a,**k);v=AUX.pop('v',None)
  return out if v is None else out+v

def build_model(c):
 net=ORIG_BUILD(c);p=c['skip_training'];st={};net._st=st
 def block_forward(self,x,mem,previous,intervention=None):
  r=self.bn2(self.conv2(e.F.relu(self.bn1(self.conv1(x)))))
  logit=None if self.router is None else self.router(x.mean((2,3))).squeeze(1)
  if logit is not None:r=r*(2*logit.sigmoid())[:,None,None,None]
  if self.first:st['ema']=previous;st['r_prev']=None
  score=rel(x-st['ema'],x).detach() if logit is None else logit;st['ema']=.5*st['ema']+.5*x
  if self.training:
   if p['smooth']>0 and not self.prot and st['r_prev'] is not None:st['aux'].append(((r-st['r_prev']).flatten(1).square().sum(1)/(x.flatten(1).square().sum(1)+EPS)).mean())
   st['r_prev']=None if self.prot else r
   if not self.prot:
    drop=e.torch.zeros(x.shape[0],dtype=e.torch.bool,device=x.device)
    if p['q_gate']>0:sd=score.detach().float();drop|=sd<e.torch.quantile(sd,p['q_gate'])
    if p['q_rand']>0:drop|=e.torch.rand(x.shape[0],device=x.device)<p['q_rand']
    r=r*(~drop).to(r.dtype)[:,None,None,None];st['drops'][self.index]=drop.detach()
  eta,beta=self.coefficients();before=mem;after=None
  if c['method']=='resnet':s=self.proj(x)
  else:
   if mem is None:mem=x
   before=mem;after=(1-eta)*mem+eta*x;s=(1-beta)*x+beta*(before if c.get('memory_read')=='previous' else after)
  pre=r+s;out=e.F.relu(pre)
  return out,after,x,dict(block=self.index,stage=self.index//c['blocks_per_stage'],entry=False,x=x,r=r,s=s,pre=pre,out=out,mem_before=before,mem_after=after,eta=eta,beta=beta,score=score)
 for b in net.blocks:
  if not b.entry:
   b.first=b.index%c['blocks_per_stage']==1;b.prot=protected(c,b.index);b.router=None;b.forward=types.MethodType(block_forward,b)
   if p.get('router') and not b.prot:b.router=e.nn.Linear(b.conv1.in_channels,1);e.nn.init.zeros_(b.router.weight);e.nn.init.zeros_(b.router.bias)
 orig=net.forward
 def net_forward(self,x,capture=False,intervention=None):
  st.clear();st['aux']=[];st['drops']={};out=orig(x,capture,intervention)
  if self.training and st['aux']:AUX['v']=p['smooth']*e.torch.stack(st['aux']).mean()
  return out
 net.forward=types.MethodType(net_forward,net);return net

def deps():ORIG_DEPS();e.F=FProxy(e.F)
def patch(variant):
 global V;V=variant;e.build_model=build_model;e.scientific_config=scientific_config;e.make_plan=make_plan;e.source_hash=code_hash;e.load_dependencies=deps

def main():
 argv=sys.argv[1:]
 if '--variant' not in argv or '--output' not in argv:raise SystemExit('Pass --variant {%s} and --output (a new root)'%','.join(VARIANTS))
 i=argv.index('--variant');variant=argv[i+1];del argv[i:i+2]
 if variant not in VARIANTS:raise SystemExit('unknown variant '+variant)
 patch(variant)
 for k,v in [('--datasets',['cifar100']),('--seeds',['0','4','42']),('--batches',['128']),('--memory-read',['previous'])]:
  if k not in argv:argv+=[k,*v]
 if '--run' in argv:install();argv+=['--resume','--workers','0']
 sys.argv=[sys.argv[0],'--suite','core',*argv];e.main()
if __name__=='__main__':main()
