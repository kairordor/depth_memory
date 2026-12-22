#!/usr/bin/env python3
"""CPU checks for compute_v2 (no data, no GPU, writes nothing): run before any training.
Usage (from depth_memory_study/): CUDA_VISIBLE_DEVICES="" /home/jem/venvs/ml/bin/python compute_v2/test_skip.py"""
import sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'compute_v1'))
import depth_memory_experiment as e
ORIG=e.build_model
import skip_train as t
e.load_dependencies()

def config(variant):
 t.patch(variant)
 with tempfile.TemporaryDirectory() as d:a=e.args_parser().parse_args(['--suite','core','--datasets','cifar100','--batches','128','--seeds','0','--memory-read','previous','--output',d])
 pl=t.make_plan(a);assert len(pl)==1 and pl[0]['method']=='resnet' and pl[0]['skip_training']['variant']==variant;return pl[0]

torch=e.torch;torch.manual_seed(0);x=torch.randn(256,3,32,32);y=torch.randint(0,100,(256,))
ids=set()
for v,p in t.VARIANTS.items():
 c=config(v);ids.add(c['run_id']);net=e.build_model(c);prot=[b.index for b in net.blocks if not b.entry and b.prot]
 assert prot==[4,9,14],prot
 # 1. Evaluation mode: no drops, identical to the unpatched model with the same weights.
 net.eval();ref=ORIG(c);ref.load_state_dict(net.state_dict(),strict=False);ref.eval()
 with torch.no_grad():assert torch.allclose(net(x),ref(x),atol=1e-6),'eval forward must equal original'
 assert 'v' not in t.AUX
 if p.get('router'):
  assert sum(b.router is not None for b in net.blocks if not b.entry)==9
  with torch.no_grad():
   for b in net.blocks:
    if not b.entry and b.router is not None:b.router.weight.normal_(0,.5)
 # 2. Training: protected blocks never dropped; realized drop rate at the others close to target.
 net.train();rates={}
 for _ in range(20):
  t.AUX.clear();net(x)
  for k,m in net._st['drops'].items():rates.setdefault(k,[]).append(float(m.float().mean()))
 assert not set(rates)&set(prot) and len(rates)==9,sorted(rates)
 target=p['q_gate']+(1-p['q_gate'])*p['q_rand'];mean=sum(sum(r) for r in rates.values())/sum(len(r) for r in rates.values())
 assert abs(mean-target)<.02,(v,mean,target)
 # 3. Gate drops are the low-score images of the batch.
 if p['q_gate']>0:
  t.AUX.clear();_,rec=net(x,capture=True);r1=next(r for r in rec if r['block']==1);d=net._st['drops'][1]
  low=r1['score']<torch.quantile(r1['score'].float(),p['q_gate']);assert d[low].all(),'every low-score image must be dropped'
 # 4. Smoothness penalty: added to the loss exactly once, positive, with gradient into the branches.
 t.AUX.clear();net.zero_grad();z=net(x);has='v' in t.AUX;val=float(t.AUX['v']) if has else 0.
 base=float(torch.nn.functional.cross_entropy(z,y));loss=t.FProxy(torch.nn.functional).cross_entropy(z,y)
 assert 'v' not in t.AUX and abs(float(loss)-base-val)<1e-5
 assert has==(p['smooth']>0),(v,has)
 if has:assert val>0;loss.backward();assert net.blocks[2].conv2.weight.grad is not None
 if p.get('router'):net.zero_grad();e.torch.nn.functional.cross_entropy(net(x),y).backward();assert float(net.blocks[2].router.weight.grad.abs().sum())>0,'router needs gradient'
 print(f'{v}: protected {prot}, drop rate {mean:.3f} (target {target:.4f}), penalty {val:.4f}, eval==original')
assert len(ids)==4,'variants must have distinct run IDs'
# 5. skip_eval: unprotected blocks, and the masked compute_v1 forward reproduces the model.
import skip_eval as se,gate_eval as g
c=config('gatesd');net=e.build_model(c).eval();assert se.unprotected(net,c)==[1,2,3,6,7,8,11,12,13]
with torch.no_grad():assert float((g.forward(net,c,x[:32])[0]-net(x[:32])).abs().max())<1e-5
print('ALL compute_v2 CPU checks PASS')
# 6. modprot in skip_eval: router-aware forward reproduces the trained model; a gate decision on the router logit masks the low-logit images.
se.GE=g;c=config('modprot');net=se.build(c).eval()
with torch.no_grad():
 for b in net.blocks:
  if not b.entry and b.router is not None:b.router.weight.normal_(0,.5)
 assert float((se.fwd(net,c,x[:32])[0]-net(x[:32])).abs().max())<1e-5,'modprot eval forward'
 _,m,_,_=se.fwd(net,c,x[:32],lambda k,sc:(sc['gate']<sc['gate'].median()) if k==1 else None);assert 10<=int(m[1].sum())<=16
print('modprot eval forward PASS')
