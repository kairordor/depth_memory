#!/usr/bin/env python3
"""Test 1 (compute_v1): per-image, training-free block skipping driven by depth-history statistics.
Read-only on checkpoints: loads runs/<id>/best.pt from --study, never trains or writes there.
At eligible block l the gate sees statistics available BEFORE the residual branch runs:
 ema : ||x_l - E_{l-1}|| / ||x_l||, E = shadow EMA (eta .5) of block inputs, reset to the projected stage-entry input (same policy as memory)
 prev: ||x_l - x_{l-1}|| / ||x_l||, x_{l-1} = previous block input (projected input after a stage entry)
Controls: random (Bernoulli at the gate's realized per-block rate, same eval images), oracle ||F(x_l)||/||x_l|| (needs the branch: upper bound, saves nothing),
static late/distributed patterns (all images). A skipped block outputs ReLU(S_l); memory is still written (as phase 2). Stage entries are never skipped.
Thresholds tau_l(p) = p-quantile of the block-l score on the calibration half of validation, calibrated sequentially (earlier blocks already gated)."""
import argparse,hashlib,json,math,sys,time,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
import depth_memory_experiment as e

GATES=['ema','prev','oracle'];RATES=[.1,.25,.5];STATIC=[('late',.25),('late',.5),('distributed',.25),('distributed',.5)];RANKED=[('simrank',.25),('simrank',.5),('lesionrank',.25),('lesionrank',.5)];METHODS=['resnet','memory_fixed','memory_learned'];EPS=1e-12;CAL=2500

def args_parser():
 p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--study',type=Path,required=True,help='Root with runs/<id>/best.pt (read only)');p.add_argument('--output',type=Path,required=True)
 p.add_argument('--data',type=Path,default=Path('/home/jem/jem/data'));p.add_argument('--split',choices=['val','test'],default='val',help='val = second half of validation; test only when jem says so')
 p.add_argument('--datasets',nargs='+',default=['cifar10','cifar100']);p.add_argument('--methods',nargs='+',default=METHODS);p.add_argument('--train-batch',type=int,default=128)
 p.add_argument('--batch',type=int,default=250);p.add_argument('--random-seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--device',default='auto')
 p.add_argument('--max-runs',type=int,default=0);p.add_argument('--latency',action='store_true',help='Batch-1 latency with real skipping (GPU shared: secondary)');p.add_argument('--latency-images',type=int,default=300)
 p.add_argument('--summarize',action='store_true')
 return p

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),HERE.parent/'depth_memory_experiment.py'])).hexdigest()

def branch(b,x):return b.bn2(b.conv2(e.F.relu(b.bn1(b.conv1(x)))))
def rel(a,b):return a.flatten(1).norm(dim=1)/(b.flatten(1).norm(dim=1)+EPS)

def forward(net,c,x,decide=None,need_scores=False):
 """decide(block,scores,r_lazy)->bool[B] skip mask or None. Returns logits, {block:mask}, {block:{gate:score}}, {block:branch MACs per image}.
 Accuracy-exact masking: r is computed for the batch and zeroed where skipped; eval-mode BN is per sample, so a skipped image gets exactly ReLU(S)."""
 x=net.stem(x);mem=None;prev=None;ema=None;masks={};scores={};bm={};read=c.get('memory_read')
 for b in net.blocks:
  if b.entry:
   x2,mem,prev,rec=b(x,None,None);ema=rec['s'];x=x2;continue
  eta,beta=b.coefficients();sc=dict(ema=rel(x-ema,x),prev=rel(x-prev,x))
  r=branch(b,x);sc['oracle']=rel(r,x);bm[b.index]=int(r[0].numel()*(b.conv1.in_channels*9+b.conv2.in_channels*9))
  if c['method']=='resnet':s=b.proj(x);after=None
  else:
   m0=x if mem is None else mem;after=(1-eta)*m0+eta*x;s=(1-beta)*x+beta*(m0 if read=='previous' else after)
  m=decide(b.index,sc) if decide else None
  if m is not None:masks[b.index]=m;r=r*(~m).to(r.dtype)[:,None,None,None]
  if need_scores:scores[b.index]={k:v.detach().cpu() for k,v in sc.items()}
  ema=.5*ema+.5*x;prev=x;mem=after;x=e.F.relu(r+s)
 return net.fc(x.mean((2,3))),masks,scores,bm

def total_macs(net,x):
 tot=[0];hs=[]
 def hook(m,i,o):tot[0]+=o.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1] if isinstance(m,e.nn.Conv2d) else o.numel()*m.in_features
 for m in net.modules():
  if isinstance(m,(e.nn.Conv2d,e.nn.Linear)):hs.append(m.register_forward_hook(hook))
 with e.torch.no_grad():net(x)
 for h in hs:h.remove()
 return tot[0]//len(x)

def batches(ds,bs,device):
 for x,y,ix in e.loader(ds,bs,0):yield x.to(device),y.to(device)

def run_condition(net,c,ds,bs,device,decide):
 correct=[];loss=0.;cnt={};n=0
 with e.torch.no_grad():
  for x,y in batches(ds,bs,device):
   z,masks,_,bm=forward(net,c,x,decide)
   if not e.torch.isfinite(z).all():raise FloatingPointError('Nonfinite logits')
   loss+=float(e.F.cross_entropy(z,y,reduction='sum'));correct.append((z.argmax(1)==y).cpu());n+=len(y)
   for k,m in masks.items():cnt[k]=cnt.get(k,0)+int(m.sum())
 correct=e.torch.cat(correct);rates={k:v/n for k,v in cnt.items()}
 return dict(accuracy=100*float(correct.float().mean()),loss=loss/n,n=n,skip_rate=rates),correct,bm

def thresholds(net,c,ds,bs,device):
 """Sequential calibration: one forward over the whole calibration set per (gate,p); tau_l is the p-quantile of block l's score
 GIVEN that earlier blocks are already gated with their tau. Calibrating on the full forward instead cascades (later scores shrink once
 earlier blocks are skipped, so realized skipping far exceeds p); found in the Dec 17 real-checkpoint check before any study run."""
 xs=e.torch.cat([x for x,y in batches(ds,bs,device)]);tau={}
 with e.torch.no_grad():
  for g in GATES:
   for p in RATES:
    def decide(k,sc,g=g,p=p):
     t=float(e.torch.quantile(sc[g].double(),p));tau.setdefault(g,{}).setdefault(k,{})[p]=t;return sc[g]<t
    forward(net,c,xs,decide)
 return tau

def rankings(net,c,ds,bs,device,eligible):
 """Prior static baselines, ranked on the calibration set only (same blocks skipped for every image).
 simrank (ShortGPT / Flash-Unified style): mean per-image cosine(x_l, out_l) in the full forward; most similar (most identity-like) first.
 lesionrank (Veit et al. 2016 lesion study): calibration accuracy drop when block l alone is skipped; smallest drop first. Ties: block order."""
 cs={k:[] for k in eligible}
 with e.torch.no_grad():
  for x,y in batches(ds,bs,device):
   _,rec=net(x,capture=True)
   for r in rec:
    if r['block'] in cs:a=r['x'].flatten(1);b=r['out'].flatten(1);cs[r['block']].append(((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+EPS)).cpu())
 cosm={k:float(e.torch.cat(v).mean()) for k,v in cs.items()}
 base=run_condition(net,c,ds,bs,device,None)[0]['accuracy'];drop={}
 for k in eligible:drop[k]=base-run_condition(net,c,ds,bs,device,lambda j,sc,k=k:e.torch.full_like(sc['ema'],j==k,dtype=e.torch.bool))[0]['accuracy']
 return dict(simrank=sorted(eligible,key=lambda k:(-cosm[k],k)),lesionrank=sorted(eligible,key=lambda k:(drop[k],k)),cosine=cosm,lesion_drop=drop)

def static_blocks(eligible,pattern,frac):
 k=math.floor(len(eligible)*frac+.5)
 return (eligible[-k:] if pattern=='late' else [eligible[math.ceil(j*len(eligible)/k)-1] for j in range(1,k+1)]) if k else []

def latency(net,c,ds,device,tau,static,images):
 """Batch 1, real skipping (branch not executed), gate decision forces a host sync per block as a deployed gate would."""
 xs=[ds[i][0][None].to(device) for i in range(images)];eligible=[b.index for b in net.blocks if not b.entry]
 def one(x,mode):
  x=net.stem(x);mem=None;prev=None;ema=None;read=c.get('memory_read')
  for b in net.blocks:
   if b.entry:x,mem,prev,rec=b(x,None,None);ema=rec['s'];continue
   eta,beta=b.coefficients()
   skip=(b.index in static) if mode=='static' else (mode=='gate' and bool(rel(x-ema,x)<tau[b.index]))
   if c['method']=='resnet':s=x;after=None
   else:m0=x if mem is None else mem;after=(1-eta)*m0+eta*x;s=(1-beta)*x+beta*(m0 if read=='previous' else after)
   if mode=='gate':ema=.5*ema+.5*x
   prev=x;mem=after;x=e.F.relu(s if skip else branch(b,x)+s)
  return net.fc(x.mean((2,3)))
 def sync():
  if device.type=='cuda':e.torch.cuda.synchronize(device)
 out={}
 with e.torch.no_grad():
  for mode in ['full','gate','static']:
   for x in xs[:20]:one(x,mode)
   sync();t=[]
   for x in xs:sync();t0=time.perf_counter();one(x,mode);sync();t.append((time.perf_counter()-t0)*1000)
   out[mode]=dict(median_ms=statistics.median(t),mean_ms=statistics.mean(t))
 return out

def evaluate_run(c,a,data,device,dest):
 raw,test,ti,vi=data;cal=e.ImageSubset(raw,vi[:CAL],c['dataset'])
 ev=e.ImageSubset(raw,vi[CAL:],c['dataset']) if a.split=='val' else e.ImageSubset(test,range(len(test)),c['dataset'])
 ck=e.tensor_load(a.study/'runs'/c['run_id']/'best.pt');
 if ck['config']!=c:raise RuntimeError('Checkpoint config differs from plan')
 net=e.build_model(c).to(device);net.load_state_dict(ck['model']);net.eval()
 eligible=[b.index for b in net.blocks if not b.entry];full_macs=total_macs(net,cal[0][0][None].to(device))
 tau=thresholds(net,c,cal,a.batch,device);rows=[];bits={}
 def add(name,gate,rate,rseed,res,correct,bm):
  saved=sum(bm[k]*v for k,v in res['skip_rate'].items());rows.append(dict(condition=name,gate=gate,rate=rate,random_seed=rseed,accuracy=res['accuracy'],loss=res['loss'],n=res['n'],mean_skip_fraction=sum(res['skip_rate'].values())/len(eligible),mac_fraction=1-saved/full_macs,skip_rate={str(k):v for k,v in res['skip_rate'].items()}));bits[name]=correct.numpy()
 res,cor,bm=run_condition(net,c,ev,a.batch,device,None);add('full','none',0,None,res,cor,bm)
 # Reproduction check: masked forward with no skipping equals the model's own forward.
 with e.torch.no_grad():
  x,y=next(batches(ev,a.batch,device));repro=float((forward(net,c,x)[0]-net(x)).abs().max())
 for g in GATES:
  for p in RATES:
   t={k:tau[g][k][p] for k in eligible}
   res,cor,bm=run_condition(net,c,ev,a.batch,device,lambda k,sc,t=t,g=g:sc[g]<t[k]);add(f'{g}_p{p}',g,p,None,res,cor,bm)
   q=res['skip_rate']
   for rs in a.random_seeds:
    gen=e.torch.Generator(device=device).manual_seed(rs*1000+int(p*100))
    def rnd(k,sc,q=q,gen=gen):return e.torch.rand(sc['ema'].shape[0],generator=gen,device=sc['ema'].device)<q[k]
    res2,cor2,_=run_condition(net,c,ev,a.batch,device,rnd);add(f'random_{g}_p{p}_s{rs}',f'random_{g}',p,rs,res2,cor2,bm)
 for pattern,frac in STATIC:
  blocks=set(static_blocks(eligible,pattern,frac))
  res,cor,bm=run_condition(net,c,ev,a.batch,device,lambda k,sc,blocks=blocks:e.torch.full_like(sc['ema'],k in blocks,dtype=e.torch.bool));add(f'{pattern}_f{frac}',pattern,frac,None,res,cor,bm)
 ranks=rankings(net,c,cal,a.batch,device,eligible)
 for kind,frac in RANKED:
  blocks=set(ranks[kind][:math.floor(len(eligible)*frac+.5)])
  res,cor,bm=run_condition(net,c,ev,a.batch,device,lambda k,sc,blocks=blocks:e.torch.full_like(sc['ema'],k in blocks,dtype=e.torch.bool));add(f'{kind}_f{frac}',kind,frac,None,res,cor,bm)
 lat={}
 if a.latency:
  for p in RATES:lat[str(p)]=latency(net,c,ev,device,{k:tau['ema'][k][p] for k in eligible},set(static_blocks(eligible,'distributed',p)),a.latency_images)
 dest.mkdir(parents=True,exist_ok=True);e.np.savez_compressed(dest/'correct.npz',**bits)
 gpu=e.torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'
 e.atomic_json(dest/'result.json',dict(config=c,split=a.split,eval_n=len(ev),calibration_n=CAL,thresholds={g:{str(k):v for k,v in d.items()} for g,d in tau.items()},full_macs=full_macs,eligible=eligible,repro_max_abs=repro,rankings={k:({str(j):v for j,v in x.items()} if isinstance(x,dict) else x) for k,x in ranks.items()},conditions=rows,latency=lat,device=gpu,code_sha256=code_hash(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
 return rows,repro

def plan(a):
 out=[]
 for d in sorted((a.study/'runs').iterdir()):
  cf=d/'config.json';st=d/'status.json'
  if not cf.exists() or not st.exists() or json.loads(st.read_text())['state']!='completed':continue
  c=json.loads(cf.read_text())
  if c['dataset'] in a.datasets and c['method'] in a.methods and c['batch_size']==a.train_batch and (c['method']!='memory_fixed' or (c['eta'],c['beta'])==(.5,.5)):out.append(c)
 return out

def main():
 a=args_parser().parse_args()
 if a.summarize:
  import summarize_gate;summarize_gate.main(a.output);return
 e.load_dependencies()
 import fcntl;a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.lock').open('a+')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('Another process owns this output directory')
 proto=dict(study=str(a.study.resolve()),split=a.split,gates=GATES,rates=RATES,static=STATIC,ranked=RANKED,random_seeds=a.random_seeds,calibration='validation[:2500], sequential',evaluation='validation[2500:]' if a.split=='val' else 'test',code_sha256=code_hash())
 pf=a.output/'protocol.json'
 if pf.exists() and json.loads(pf.read_text())!=proto:raise SystemExit('Protocol/code differs from existing output; use a new --output')
 e.atomic_json(pf,proto)
 device=e.torch.device(('cuda' if e.torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device);e.torch.backends.cudnn.benchmark=False
 runs=plan(a);print('planned',len(runs),flush=True);cache={};done=0
 for c in runs:
  dest=a.output/'runs'/c['run_id']
  if (dest/'result.json').exists():print('SKIP',c['run_id'],flush=True);continue
  if a.max_runs and done>=a.max_runs:break
  if c['dataset'] not in cache:
   sa=e.args_parser().parse_args([]);sa.data=a.data;sa.output=a.output;cache[c['dataset']]=e.datasets(sa,c['dataset'])
  t0=time.time();rows,repro=evaluate_run(c,a,cache[c['dataset']],device,dest);done+=1
  f=next(r for r in rows if r['condition']=='full');g=next(r for r in rows if r['condition']=='ema_p0.25');rr=[r['accuracy'] for r in rows if r['gate']=='random_ema' and r['rate']==.25]
  print(f"DONE {c['run_id']} {time.time()-t0:.0f}s full {f['accuracy']:.2f} ema25 {g['accuracy']:.2f} (MAC {g['mac_fraction']:.3f}) random25 {sum(rr)/len(rr):.2f} repro {repro:.1e}",flush=True)
 print('done',flush=True)

if __name__=='__main__':main()
