#!/usr/bin/env python3
"""compute_v3 evaluation: compute_v2/skip_eval.py unchanged (imported, never modified) except (a) checkpoints are built with skip_train_v3 and
(b) the router-aware forward feeds the router the same features as in training (skip_train_v3.feats). Same split, rates, controls, summary.
Usage: compute_v3/skip_eval_v3.py --study compute_v3/results_modhist_v --output compute_v3/eval/modhist_v ; --summarize compute_v3/eval"""
import sys,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
for q in [ROOT,ROOT/'compute_v1',ROOT/'compute_v2',HERE]:sys.path.insert(0,str(q))
import depth_memory_experiment as e
import skip_eval as se
import skip_train_v3 as v3

def build(c):
 if 'skip_training' not in c:return e.build_model(c)
 v3.patch(c['skip_training']['variant']);return v3.build_model(c)

def fwd(net,c,x,decide=None):
 g=se.GE;x=net.stem(x);masks={};bm={};ema=None
 for b in net.blocks:
  if b.entry:x,_,_,rec=b(x,None,None);ema=rec['s'];continue
  r=g.branch(b,x);bm[b.index]=int(r[0].numel()*(b.conv1.in_channels*9+b.conv2.in_channels*9));router=getattr(b,'router',None)
  if router is not None:lg=router(v3.feats(b.rkind,x,ema)).squeeze(1);r=r*(2*lg.sigmoid())[:,None,None,None];sc=dict(gate=lg)
  else:sc=dict(gate=g.rel(x-ema,x))
  s=b.proj(x);m=decide(b.index,sc) if decide else None
  if m is not None:masks[b.index]=m;r=r*(~m).to(r.dtype)[:,None,None,None]
  ema=.5*ema+.5*x;x=e.F.relu(r+s)
 return net.fc(x.mean((2,3))),masks,None,bm

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),HERE/'skip_train_v3.py',ROOT/'compute_v2/skip_eval.py',ROOT/'compute_v2/skip_train.py',ROOT/'compute_v1/gate_eval.py',ROOT/'depth_memory_experiment.py'])).hexdigest()
se.build=build;se.fwd=fwd;se.code_hash=code_hash
if __name__=='__main__':se.main()
