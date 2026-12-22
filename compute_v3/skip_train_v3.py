#!/usr/bin/env python3
"""compute_v3 (experiment E, see PROTOCOL.md): MoD-style learned router that also sees the depth history. Reuses compute_v2/skip_train.py
(imported, never modified): same protection, drop rule, scaling and recipe as modprot; only the router input differs:
 modhist_s : [GAP(x), s],  s = ||x-E||/||x||        modhist_v : [GAP(x), GAP(x-E)]        (E = shadow EMA before the update at this block)
'modprot' is also accepted here (router on GAP(x)); with it this file reproduces compute_v2 modprot exactly (checked in test_v3.py), but its runs are
NOT retrained: the compute_v2 runs are the reference.
Usage (from depth_memory_study/): compute_v3/skip_train_v3.py --variant modhist_v --output compute_v3/results_modhist_v --data /home/jem/jem/data --run"""
import hashlib,sys,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'compute_v2'))
import depth_memory_experiment as e
import skip_train as t
KIND=dict(modprot='gap',modhist_s='s',modhist_v='v')
t.VARIANTS['modhist_s']=dict(t.VARIANTS['modprot'],router='MoD-style learned, input [GAP(x), ||x-E||/||x||]; zero init; kept branch x 2*sigmoid(logit); drop lowest-logit 25% of batch + random .15')
t.VARIANTS['modhist_v']=dict(t.VARIANTS['modprot'],router='MoD-style learned, input [GAP(x), GAP(x-E)]; zero init; kept branch x 2*sigmoid(logit); drop lowest-logit 25% of batch + random .15')
ORIG_BUILD=e.build_model;rel=t.rel;EPS=t.EPS

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),ROOT/'compute_v2/skip_train.py',ROOT/'depth_memory_experiment.py'])).hexdigest()
def feats(kind,x,ema):
 """Router input; identical in training and in skip_eval_v3 (ema = E_{l-1}, before the update at this block)."""
 xb=x.mean((2,3))
 if kind=='gap':return xb
 if kind=='s':return e.torch.cat([xb,rel(x-ema,x)[:,None]],1)
 return e.torch.cat([xb,(x-ema).mean((2,3))],1)
def n_in(kind,C):return dict(gap=C,s=C+1,v=2*C)[kind]

def build_model(c):
 net=ORIG_BUILD(c);p=c['skip_training'];kind=KIND.get(p['variant']);st={};net._st=st
 def block_forward(self,x,mem,previous,intervention=None):
  if self.first:st['ema']=previous;st['r_prev']=None
  r=self.bn2(self.conv2(e.F.relu(self.bn1(self.conv1(x)))))
  logit=None if self.router is None else self.router(feats(kind,x,st['ema'])).squeeze(1)
  if logit is not None:r=r*(2*logit.sigmoid())[:,None,None,None]
  score=rel(x-st['ema'],x).detach() if logit is None else logit;st['ema']=.5*st['ema']+.5*x
  if self.training:
   if p['smooth']>0 and not self.prot and st['r_prev'] is not None:st['aux'].append(((r-st['r_prev']).flatten(1).square().sum(1)/(x.flatten(1).square().sum(1)+EPS)).mean())
   st['r_prev']=None if self.prot else r
   if not self.prot:
    drop=e.torch.zeros(x.shape[0],dtype=e.torch.bool,device=x.device)
    if p['q_gate']>0:sd=score.detach().float();drop|=sd<e.torch.quantile(sd,p['q_gate'])
    if p['q_rand']>0:drop|=e.torch.rand(x.shape[0],device=x.device)<p['q_rand']
    r=r*(~drop).to(r.dtype)[:,None,None,None];st['drops'][self.index]=drop.detach()
  eta,beta=self.coefficients();assert c['method']=='resnet';s=self.proj(x);pre=r+s;out=e.F.relu(pre)   # compute_v2 trains ResNet only
  return out,None,x,dict(block=self.index,stage=self.index//c['blocks_per_stage'],entry=False,x=x,r=r,s=s,pre=pre,out=out,mem_before=mem,mem_after=None,eta=eta,beta=beta,score=score)
 for b in net.blocks:
  if not b.entry:
   b.first=b.index%c['blocks_per_stage']==1;b.prot=t.protected(c,b.index);b.router=None;b.rkind=kind;b.forward=types.MethodType(block_forward,b)
   if kind and not b.prot:C=b.conv1.in_channels;b.router=e.nn.Linear(n_in(kind,C),1);e.nn.init.zeros_(b.router.weight);e.nn.init.zeros_(b.router.bias)
 orig=net.forward
 def net_forward(self,x,capture=False,intervention=None):
  st.clear();st['aux']=[];st['drops']={};out=orig(x,capture,intervention)
  if self.training and st['aux']:t.AUX['v']=p['smooth']*e.torch.stack(st['aux']).mean()
  return out
 net.forward=types.MethodType(net_forward,net);return net

def patch(variant):
 assert variant in KIND,variant
 t.patch(variant);e.build_model=build_model;e.source_hash=code_hash;t.build_model=build_model

def main():
 argv=sys.argv[1:]
 if '--variant' not in argv or '--output' not in argv:raise SystemExit('Pass --variant {modhist_s,modhist_v} and --output (a new root)')
 i=argv.index('--variant');variant=argv[i+1];del argv[i:i+2]
 if variant not in ('modhist_s','modhist_v'):raise SystemExit('train only modhist_s / modhist_v here (modprot runs exist in compute_v2)')
 patch(variant)
 for k,v in [('--datasets',['cifar100']),('--seeds',['0','4','42']),('--batches',['128']),('--memory-read',['previous'])]:
  if k not in argv:argv+=[k,*v]
 if '--run' in argv:t.install();argv+=['--resume','--workers','0']
 sys.argv=[sys.argv[0],'--suite','core',*argv];e.main()
if __name__=='__main__':main()
