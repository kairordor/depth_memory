#!/usr/bin/env python3
"""CPU checks on synthetic data for compute_v1 (no dataset, no GPU, no real checkpoints written).
Run: CUDA_VISIBLE_DEVICES="" /home/jem/venvs/ml/bin/python compute_v1/test_setup.py"""
import json,sys,tempfile,types,copy,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE))
import depth_memory_experiment as e
e.load_dependencies();import gate_eval as g,evaluate_efficiency as eff,sd_train as sd
torch=e.torch;torch.manual_seed(0);ok=[]
def check(name,cond,info=''):
 print(('PASS ' if cond else 'FAIL ')+name,info,flush=True);ok.append(bool(cond))
def cfg(method,read='previous',seed=0,dataset='cifar10'):
 a=e.args_parser().parse_args(['--suite','core','--batches','128','--seeds',str(seed),'--datasets',dataset,'--memory-read',read,'--epochs','1'])
 return next(c for c in e.make_plan(a) if c['method']==method)
def model(c):
 net=e.build_model(c)
 with torch.no_grad():
  for m in net.modules():
   if isinstance(m,torch.nn.BatchNorm2d):m.running_mean.uniform_(-.2,.2);m.running_var.uniform_(.5,1.5);m.weight.uniform_(.5,1.5);m.bias.uniform_(-.2,.2)
  for b in net.blocks:
   if hasattr(b,'raw_eta'):b.raw_eta.fill_(float(torch.randn(())));b.raw_beta.fill_(float(torch.randn(())*.5))
 return net.eval()
x=torch.randn(8,3,32,32)
for method in g.METHODS:
 for read in ['previous','updated']:
  c=cfg(method,read);net=model(c)
  with torch.no_grad():z0=net(x);z1,_,_,bm=g.forward(net,c,x)
  check(f'masked forward = model forward ({method},{read})',float((z0-z1).abs().max())<1e-5,float((z0-z1).abs().max()))
 # skip semantics vs phase-2 skip_blocks (updated read only there)
 c=cfg(method,'updated');net=model(c);ref=copy.deepcopy(net);idx=eff.skip_blocks(ref,method,.5,'distributed')
 with torch.no_grad():zr=ref(x);zs,_,_,_=g.forward(net,c,x,lambda k,sc:torch.full_like(sc['ema'],k in idx,dtype=torch.bool))
 check(f'skip = phase-2 skip_blocks ({method})',float((zr-zs).abs().max())<1e-5,float((zr-zs).abs().max()))
 # MACs
 c=cfg(method);net=model(c);full=g.total_macs(net,x[:1]);_,_,_,bm=g.forward(net,c,x[:1]);ref=copy.deepcopy(net);eff.skip_blocks(ref,method,1.,'late')
 check(f'MACs: full - sum(branch) = all-skipped hook count ({method})',full-sum(bm.values())==eff.macs(ref,x[:1]),(full,sum(bm.values()),eff.macs(ref,x[:1])))
 check(f'MACs = phase-2 hook count ({method})',full==eff.macs(net,x[:1]))
# sequential calibration: on the calibration set itself every block skips a fraction p
class Fake:
 def __init__(s,n,seed):gg=torch.Generator().manual_seed(seed);s.x=(torch.rand(n,32,32,3,generator=gg)*255).to(torch.uint8).numpy();s.y=torch.randint(0,10,(n,),generator=gg).tolist()
 def __len__(s):return len(s.y)
 def __getitem__(s,i):return s.x[i],s.y[i]
raw=Fake(200,1);test=Fake(60,2);vi=list(range(120));ti=list(range(120,200));g.CAL=80
c=cfg('memory_learned');net=model(c);cal=e.ImageSubset(raw,vi[:80],'cifar10');tau=g.thresholds(net,c,cal,32,torch.device('cpu'))
first=[b.index for b in net.blocks if not b.entry][0]
for p in g.RATES:
 for gate in g.GATES:
  res,_,_=g.run_condition(net,c,cal,32,torch.device('cpu'),lambda k,sc:sc[gate]<tau[gate][k][p])
  worst=max(abs(v-p) for v in res['skip_rate'].values())
  check(f'sequential calibration: every block rate = p on calibration set ({gate}, p={p})',worst<=2/80+1e-9,round(worst,4))
# end to end on a fake study root
with tempfile.TemporaryDirectory() as td:
 td=Path(td);study=td/'study'
 for method in g.METHODS:
  c=cfg(method);d=study/'runs'/c['run_id'];d.mkdir(parents=True);net=model(c)
  torch.save(dict(config=c,epoch=1,validation={},model=net.state_dict()),d/'best.pt');(d/'config.json').write_text(json.dumps(c));(d/'status.json').write_text(json.dumps(dict(state='completed')))
 a=g.args_parser().parse_args(['--study',str(study),'--output',str(td/'out'),'--batch','16','--latency','--latency-images','22']);a.output.mkdir()
 runs=g.plan(a);check('plan finds 3 fake runs',len(runs)==3)
 for c in runs:
  rows,repro=g.evaluate_run(c,a,(raw,test,ti,vi),torch.device('cpu'),a.output/'runs'/c['run_id'])
  names={r['condition'] for r in rows}
  check(f'end-to-end conditions ({c["method"]})',len(rows)==1+9+27+4+4 and {'simrank_f0.25','lesionrank_f0.5'}<=names and 'ema_p0.25' in names and repro<1e-5,(len(rows),repro))
  rr=[r for r in rows if r['condition']=='late_f0.5'][0];check(f'late 50% MAC fraction < 1 ({c["method"]})',rr['mac_fraction']<1 and abs(rr['mean_skip_fraction']-.5)<1e-9,rr['mac_fraction'])
 import summarize_gate;summarize_gate.main(a.output);check('summary written',(a.output/'summary'/'primary_gate_vs_random.csv').exists())
# test 2: SD model
for method in g.METHODS:
 c=cfg(method);base=model(c);m=sd.build_model(c);m.load_state_dict(base.state_dict());m.eval()
 with torch.no_grad():d=float((m(x)-base(x)).abs().max())
 check(f'SD eval forward = original ({method})',d<1e-6,d)
 m.train();base.train()
 for b in m.blocks:
  if not b.entry:b.survival=1.
 with torch.no_grad():d=float((m(x)-base(x)).abs().max())
 check(f'SD train forward with survival 1 = original ({method})',d<1e-5,d)
 m2=sd.build_model(c);sv=[b.survival for b in m2.blocks if not b.entry];check(f'survival linear 1->.5 ({method})',abs(sv[-1]-.5)<1e-12 and all(a>b for a,b in zip(sv,sv[1:])),[round(s,3) for s in sv])
 m2.eval()
 with torch.no_grad():
  for kind in ['bypass_read','reset','freeze_write','shuffle']:m2(x,intervention=dict(block=-1,kind=kind))
check('SD interventions run',True)
# plans (no training)
with tempfile.TemporaryDirectory() as td:
 r=subprocess.run([sys.executable,str(HERE/'sd_train.py'),'--output',td+'/sd','--plan'],cwd=HERE.parent,capture_output=True,text=True);p=json.loads(Path(td+'/sd/plan.json').read_text())
 core=json.loads((HERE.parent/'results_prev'/'plan.json').read_text())['runs'];ids={c['run_id'] for c in core}
 check('SD plan: 30 runs, new IDs, stochastic_depth in config',p['run_count']==30 and not ids&{c['run_id'] for c in p['runs']} and all('stochastic_depth' in c for c in p['runs']),p['run_count'])
 r=subprocess.run([sys.executable,'depth_study.py','--blocks-per-stage','3','--output',td+'/b3','--datasets','cifar10','cifar100','--memory-read','previous','--plan'],cwd=HERE.parent,capture_output=True,text=True);p=json.loads(Path(td+'/b3/plan.json').read_text())
 check('ResNet-20 plan: 30 runs, blocks_per_stage 3',p['run_count']==30 and all(c['blocks_per_stage']==3 for c in p['runs']),p['run_count'])
print('ALL PASS' if all(ok) else f'{ok.count(False)} FAILED');sys.exit(0 if all(ok) else 1)
