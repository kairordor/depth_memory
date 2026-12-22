#!/usr/bin/env python3
"""CPU checks for compute_v3 (no data, no GPU; reads one compute_v2 modprot checkpoint read-only; writes nothing). Run before any training.
Usage (from depth_memory_study/): CUDA_VISIBLE_DEVICES="" /home/jem/venvs/ml/bin/python compute_v3/test_v3.py"""
import sys,tempfile,glob,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
for q in [ROOT,ROOT/'compute_v1',ROOT/'compute_v2',HERE]:sys.path.insert(0,str(q))
import depth_memory_experiment as e
ORIG=e.build_model
import skip_train as t
T2_BUILD=t.build_model
import skip_train_v3 as v3,skip_eval_v3 as sev,skip_eval as se,gate_eval as g
e.load_dependencies();torch=e.torch;se.GE=g

def config(variant):
 v3.patch(variant)
 with tempfile.TemporaryDirectory() as d:a=e.args_parser().parse_args(['--suite','core','--datasets','cifar100','--batches','128','--seeds','0','--memory-read','previous','--output',d])
 pl=t.make_plan(a);assert len(pl)==1 and pl[0]['skip_training']['variant']==variant;return pl[0]
def rnd(net):
 with torch.no_grad():
  for b in net.blocks:
   if not b.entry and b.router is not None:b.router.weight.normal_(0,.5);b.router.bias.normal_(0,.5)
torch.manual_seed(0);x=torch.randn(256,3,32,32);y=torch.randint(0,100,(256,))
# 1. v3 with variant modprot reproduces compute_v2 modprot exactly (train mode incl. drops with the same RNG, and eval mode).
c=config('modprot');a=T2_BUILD(c);b_=v3.build_model(c);rnd(a);b_.load_state_dict(a.state_dict())
for mode in ['train','eval']:
 getattr(a,mode)();getattr(b_,mode)()
 torch.manual_seed(1);za=a(x);torch.manual_seed(1);zb=b_(x);assert torch.allclose(za,zb,atol=1e-6),('modprot reproduction',mode)
print('v3 modprot == compute_v2 modprot (train and eval) PASS')
ids={c['run_id']}
for v,din in [('modhist_s',lambda C:C+1),('modhist_v',lambda C:2*C)]:
 c=config(v);ids.add(c['run_id']);assert c['skip_training']['router'].startswith('MoD-style learned, input'),c['skip_training']
 net=e.build_model(c);prot=[b.index for b in net.blocks if not b.entry and b.prot];assert prot==[4,9,14]
 rs=[b for b in net.blocks if not b.entry and b.router is not None];assert len(rs)==9 and all(b.router.in_features==din(b.conv1.in_channels) for b in rs)
 # 2. zero-initialised router: eval forward equals the unpatched model.
 net.eval();ref=ORIG(c);ref.load_state_dict(net.state_dict(),strict=False);ref.eval()
 with torch.no_grad():assert torch.allclose(net(x),ref(x),atol=1e-6),'eval forward must equal original at zero router'
 # 3. with random router weights: skip_eval_v3 forward reproduces the model (features identical in train-module and eval forward).
 rnd(net)
 with torch.no_grad():assert float((sev.fwd(net,c,x[:64])[0]-net(x[:64])).abs().max())<1e-5,'eval forward reproduction'
 # 4. training: protected never dropped, rate ~ .3625, low-logit images dropped.
 net.train();rates={}
 for _ in range(20):
  t.AUX.clear();net(x)
  for k,m in net._st['drops'].items():rates.setdefault(k,[]).append(float(m.float().mean()))
 assert not set(rates)&set(prot) and len(rates)==9;mean=sum(sum(r) for r in rates.values())/sum(len(r) for r in rates.values());assert abs(mean-.3625)<.02,mean
 _,rec=net(x,capture=True);r1=next(r for r in rec if r['block']==1);d=net._st['drops'][1];assert d[r1['score']<torch.quantile(r1['score'].float(),.25)].all()
 # 5. router gradient, including the history columns.
 net.zero_grad();torch.nn.functional.cross_entropy(net(x),y).backward();w=net.blocks[2].router.weight.grad;C=net.blocks[2].conv1.in_channels
 assert float(w[0,:C].abs().sum())>0 and float(w[0,C:].abs().sum())>0,'router and history columns need gradient'
 print(f'{v}: router in {rs[0].router.in_features}/{rs[-1].router.in_features}, protected {prot}, drop {mean:.3f}, eval==original, eval fwd==model, grads PASS')
assert len(ids)==3,'distinct run IDs'
# 6. real compute_v2 modprot checkpoint (read-only): v3 eval forward == original compute_v2 eval forward == stored model.
f=sorted(glob.glob(str(ROOT/'compute_v2/results_modprot/runs/*/best.pt')))[0];ck=e.tensor_load(f);c=ck['config'];net=sev.build(c);net.load_state_dict(ck['model']);net.eval()
import importlib;se2=importlib.reload(importlib.import_module('skip_eval'));se2.GE=g
with torch.no_grad():
 z=net(x[:64]);z3=sev.fwd(net,c,x[:64])[0];z2=se2.fwd(net,c,x[:64])[0]
assert float((z3-z).abs().max())<1e-5 and float((z2-z).abs().max())<1e-5,'checkpoint reproduction'
print('real modprot checkpoint: v3 eval fwd == compute_v2 eval fwd == model PASS\nALL compute_v3 CPU checks PASS')
