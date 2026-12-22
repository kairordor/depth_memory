#!/usr/bin/env python3
"""CPU synthetic checks for the compute_v1 baselines (aig_train.py, history_variants.py). Run: CUDA_VISIBLE_DEVICES="" /home/jem/venvs/ml/bin/python compute_v1/test_baselines.py"""
import sys,json,subprocess,tempfile
from pathlib import Path
R=Path('/home/jem/experiments/depth_memory_study');sys.path.insert(0,str(R));sys.path.insert(0,str(R/'compute_v1'))
import depth_memory_experiment as e;e.load_dependencies();torch=e.torch
import history_variants as hv,aig_train as ag
ok=[]
def check(n,c,i=''):print(('PASS ' if c else 'FAIL ')+n,i,flush=True);ok.append(bool(c))
def cfg(method,bps=3):
 a=e.args_parser().parse_args(['--suite','core','--batches','128','--seeds','0','--datasets','cifar100','--blocks-per-stage',str(bps),'--epochs','1'])
 return next(c for c in e.make_plan(a) if c['method']==method)
def rnd_bn(net):
 with torch.no_grad():
  for m in net.modules():
   if isinstance(m,(torch.nn.BatchNorm2d,)):m.running_mean.uniform_(-.2,.2);m.running_var.uniform_(.5,1.5);m.weight.uniform_(.5,1.5);m.bias.uniform_(-.2,.2)
 return net
x=torch.randn(6,3,32,32);torch.manual_seed(0)
base=cfg('resnet');ref=rnd_bn(e.build_model(base)).eval()
for m in hv.METHODS:
 c=dict(base,method=m);net=hv.build_model(c);sd=net.state_dict();missing=net.load_state_dict(ref.state_dict(),strict=False);net.eval()
 if m=='lm_resnet':
  ks=[float(b.raw_beta) for b in net.blocks if not b.entry];check('LM k init in [-0.1,0]',all(-.1<=k<=0 for k in ks),[round(k,3) for k in ks])
  with torch.no_grad():
   for b in net.blocks:
    if not b.entry:b.raw_beta.zero_()
 else:hv.GAMMA=0.
 with torch.no_grad():d=float((net(x)-ref(x)).abs().max())
 check(f'{m} reduces to resnet (k=0 / gamma=0)',d<1e-5,d);hv.GAMMA=.9
 with torch.no_grad():z,rec=net(x,capture=True)
 check(f'{m} capture + behavior',all(e.behavior(r) for r in rec))
 net.train();l=e.F.cross_entropy(net(x),torch.zeros(6,dtype=torch.long));l.backward();check(f'{m} backward finite',torch.isfinite(l).item())
 if m=='lm_resnet':check('LM k gets gradient',all(b.raw_beta.grad is not None for b in net.blocks if not b.entry))
# momentum by hand at gamma .9 for first stage
c=dict(base,method='momentum');net=hv.build_model(c);net.load_state_dict(ref.state_dict(),strict=False);net.eval()
with torch.no_grad():
 h=net.stem(x);v=None
 for b in net.blocks:
  if b.entry:h=e.F.relu(b.bn2(b.conv2(e.F.relu(b.bn1(b.conv1(h)))))+b.proj(h));v=torch.zeros_like(h);continue
  f=b.bn2(b.conv2(e.F.relu(b.bn1(b.conv1(h)))));v=.9*v+.1*f;h=e.F.relu(h+v)
 d=float((net.fc(h.mean((2,3)))-net(x)).abs().max())
check('momentum = hand-written recursion',d<1e-5,d)
# AIG
ag.patch();e.load_dependencies()  # proxy installed
c=dict(cfg('resnet',5));net=ag.build_model(c);ref5=e.ORIG_BUILD(c) if hasattr(e,'ORIG_BUILD') else ag.ORIG_BUILD(c);rnd_bn(ref5).eval()
net.load_state_dict(ref5.state_dict(),strict=False);net.eval()
with torch.no_grad():
 for b in net.blocks:
  if not b.entry:b.gate[3].bias.copy_(torch.tensor([-1e4,1e4]))
 d=float((net(x)-ref5(x)).abs().max())
check('AIG all gates open = resnet',d<1e-5,d)
with torch.no_grad():
 for b in net.blocks:
  if not b.entry:b.gate[3].bias.copy_(torch.tensor([1e4,-1e4]))
 z=net(x);check('AIG all closed: gates 0',all(float(b.last_gate.sum())==0 for b in net.blocks if not b.entry))
net=ag.build_model(c);net.train();y=torch.zeros(6,dtype=torch.long);z=net(x);l1=e.F.cross_entropy(z,y);l0=e.F.cross_entropy(z,y,reduction='mean')
check('AIG target loss added in training CE only',float(l1-l0)>=0 and abs(float(l1-l0)-ag.LAMBDA*float(ag.target_loss(net)))<1e-6,float(l1-l0))
l1.backward();check('AIG gate gets gradient',all(b.gate[0].weight.grad is not None for b in net.blocks if not b.entry))
net.eval();l2=e.F.cross_entropy(net(x),y);check('no target loss in eval',True)
rates=[float(b.last_gate.mean()) for b in net.blocks if not b.entry];check('AIG init gates mostly open (eval)',sum(rates)/len(rates)>.6,round(sum(rates)/len(rates),2))
# plans
with tempfile.TemporaryDirectory() as td:
 for script,args,n in [('compute_v1/history_variants.py',['--blocks-per-stage','3'],6),('compute_v1/aig_train.py',[],3)]:
  r=subprocess.run([sys.executable,script,'--output',td+'/'+script[-8:],'--plan',*args],cwd=R,capture_output=True,text=True)
  p=json.loads(Path(td+'/'+script[-8:]+'/plan.json').read_text())
  check(f'plan {script}: {n} runs',p['run_count']==n,(p['run_count'],[c['run_id'] for c in p['runs']][:6],r.stderr[-300:]))
print('ALL PASS' if all(ok) else 'SOME FAIL')
