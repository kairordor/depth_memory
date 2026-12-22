#!/usr/bin/env python3
"""compute_v2 evaluation: protected per-image skipping on trained checkpoints (read-only on every --study root; writes only to --output).
Calibration validation[:2500], evaluation validation[2500:] (test set never used). Protected = last eligible block of each stage, never skipped.
Conditions per checkpoint:
 full                     : no skipping
 pgate_p{p}               : gate score (EMA history score; for modprot the learned router logit) at the unprotected blocks only, tau_l = p-quantile, calibrated sequentially
 prand_p{p}_s{k}          : independent Bernoulli at the gate's realized per-block rates on the same blocks (3 realizations) -> same expected MACs
 plesion_k{k}             : static, the k unprotected blocks with the smallest single-block calibration lesion drop, all images
Also per image: number of skipped blocks (mean, SD, fraction of images losing >= 4 blocks) to test whether gate skips cluster on the same images.
Usage: compute_v2/skip_eval.py --study compute_v2/results_gatesd --output compute_v2/eval/results_gatesd ; --summarize compute_v2/eval"""
import argparse,json,math,sys,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'compute_v1'));sys.path.insert(0,str(HERE))
import depth_memory_experiment as e
RATES=[.25,.3625,.5];KS=[3];CAL=2500;EPS=1e-12

def code_hash():return hashlib.sha256(b''.join(p.read_bytes() for p in [Path(__file__).resolve(),HERE/'skip_train.py',ROOT/'compute_v1/gate_eval.py',ROOT/'depth_memory_experiment.py'])).hexdigest()
GE=None
def build(c):
 """compute_v2 checkpoints (config has skip_training) need the patched model (modprot has router weights); references use the plain model."""
 if 'skip_training' not in c:return e.build_model(c)
 import skip_train as t;t.patch(c['skip_training']['variant']);return t.build_model(c)
def unprotected(net,c):return [b.index for b in net.blocks if not b.entry and b.index%c['blocks_per_stage']!=c['blocks_per_stage']-1]

def fwd(net,c,x,decide=None):
 """compute_v1 gate_eval.forward plus the modprot router: sc['gate'] = router logit if the block has a router, else the EMA score (low -> skip)."""
 g=GE;x=net.stem(x);mem=None;prev=None;ema=None;masks={};bm={};read=c.get('memory_read')
 for b in net.blocks:
  if b.entry:x,mem,prev,rec=b(x,None,None);ema=rec['s'];continue
  eta,beta=b.coefficients();r=g.branch(b,x);bm[b.index]=int(r[0].numel()*(b.conv1.in_channels*9+b.conv2.in_channels*9));router=getattr(b,'router',None)
  if router is not None:lg=router(x.mean((2,3))).squeeze(1);r=r*(2*lg.sigmoid())[:,None,None,None];sc=dict(gate=lg)
  else:sc=dict(gate=g.rel(x-ema,x))
  if c['method']=='resnet':s=b.proj(x);after=None
  else:m0=x if mem is None else mem;after=(1-eta)*m0+eta*x;s=(1-beta)*x+beta*(m0 if read=='previous' else after)
  m=decide(b.index,sc) if decide else None
  if m is not None:masks[b.index]=m;r=r*(~m).to(r.dtype)[:,None,None,None]
  ema=.5*ema+.5*x;prev=x;mem=after;x=e.F.relu(r+s)
 return net.fc(x.mean((2,3))),masks,None,bm

def run(g,net,c,ds,bs,device,decide):
 cor=[];cnt=[];loss=0.;rates={};n=0
 with e.torch.no_grad():
  for x,y,_ in e.loader(ds,bs,0):
   x=x.to(device);y=y.to(device);z,masks,_,bm=fwd(net,c,x,decide)
   if not e.torch.isfinite(z).all():raise FloatingPointError('Nonfinite logits')
   loss+=float(e.F.cross_entropy(z,y,reduction='sum'));cor.append((z.argmax(1)==y).cpu());n+=len(y)
   k=e.torch.zeros(len(y),device=device)
   for b,m in masks.items():rates[b]=rates.get(b,0)+int(m.sum());k+=m.float()
   cnt.append(k.cpu())
 cnt=e.torch.cat(cnt);cor=e.torch.cat(cor)
 return dict(accuracy=100*float(cor.float().mean()),loss=loss/n,n=n,skip_rate={str(b):v/n for b,v in rates.items()},skipped_mean=float(cnt.mean()),skipped_sd=float(cnt.std()),frac_ge4=float((cnt>=4).float().mean())),bm

def calibrate(g,net,c,ds,bs,device,blocks,p):
 xs=e.torch.cat([x.to(device) for x,_,_ in e.loader(ds,bs,0)]);tau={}
 def decide(k,sc):
  if k not in blocks:return None
  tau[k]=float(e.torch.quantile(sc['gate'].double(),p));return sc['gate']<tau[k]
 with e.torch.no_grad():fwd(net,c,xs,decide)
 return tau

def evaluate(c,a,data,device,dest,study):
 import gate_eval as g;global GE;GE=g
 raw,test,ti,vi=data;cal=e.ImageSubset(raw,vi[:CAL],c['dataset']);ev=e.ImageSubset(raw,vi[CAL:],c['dataset'])
 ck=e.tensor_load(study/'runs'/c['run_id']/'best.pt')
 if ck['config']!=c:raise RuntimeError('Checkpoint config differs from run config')
 net=build(c).to(device);net.load_state_dict(ck['model']);net.eval()
 blocks=unprotected(net,c);full=g.total_macs(net,cal[0][0][None].to(device));rows=[]
 def add(name,kind,rate,seed,res,bm):rows.append(dict(condition=name,kind=kind,rate=rate,random_seed=seed,mac_fraction=1-sum(bm[int(k)]*v for k,v in res['skip_rate'].items())/full,**res))
 res,bm=run(g,net,c,ev,a.batch,device,None);add('full','none',0,None,res,bm)
 with e.torch.no_grad():
  x,_,_=next(iter(e.loader(ev,a.batch,0)));x=x.to(device);repro=float((fwd(net,c,x)[0]-net(x)).abs().max())
 for p in RATES:
  tau=calibrate(g,net,c,cal,a.batch,device,set(blocks),p)
  res,bm=run(g,net,c,ev,a.batch,device,lambda k,sc,tau=tau:(sc['gate']<tau[k]) if k in tau else None);add(f'pgate_p{p}','pgate',p,None,res,bm);q={int(k):v for k,v in res['skip_rate'].items()}
  for rs in a.random_seeds:
   gen=e.torch.Generator(device=device).manual_seed(rs*1000+int(p*1e4))
   res2,_=run(g,net,c,ev,a.batch,device,lambda k,sc,q=q,gen=gen:(e.torch.rand(sc['gate'].shape[0],generator=gen,device=sc['gate'].device)<q[k]) if k in q else None);add(f'prand_p{p}_s{rs}','prand',p,rs,res2,bm)
 base=run(g,net,c,cal,a.batch,device,None)[0]['accuracy'];drop={}
 for k in blocks:drop[k]=base-run(g,net,c,cal,a.batch,device,lambda j,sc,k=k:e.torch.full_like(sc['gate'],j==k,dtype=e.torch.bool) if j==k else None)[0]['accuracy']
 order=sorted(blocks,key=lambda k:(drop[k],k))
 for kk in KS:
  sel=set(order[:kk]);res,bm=run(g,net,c,ev,a.batch,device,lambda j,sc,sel=sel:e.torch.full_like(sc['gate'],True,dtype=e.torch.bool) if j in sel else None);add(f'plesion_k{kk}','plesion',kk,None,res,bm)
 dest.mkdir(parents=True,exist_ok=True)
 e.atomic_json(dest/'result.json',dict(config=c,study=str(study),eval_n=len(ev),calibration_n=CAL,full_macs=full,unprotected=blocks,lesion_drop={str(k):v for k,v in drop.items()},repro_max_abs=repro,conditions=rows,code_sha256=code_hash(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
 return rows,repro

def plan(study,a):
 out=[]
 for d in sorted((study/'runs').iterdir()) if (study/'runs').exists() else []:
  cf=d/'config.json';st=d/'status.json'
  if not cf.exists() or not st.exists() or json.loads(st.read_text())['state']!='completed':continue
  c=json.loads(cf.read_text())
  if c['dataset'] in a.datasets and c['method'] in a.methods and c['batch_size']==128 and c['seed'] in a.seeds:out.append(c)
 return out

def summarize(root):
 import pandas as pd,numpy as np
 rows=[]
 for f in sorted(root.glob('*/runs/*/result.json')):
  r=json.loads(f.read_text());c=r['config'];model=f.parts[-4]
  for x in r['conditions']:rows.append(dict(model=model,blocks=c['blocks_per_stage'],seed=c['seed'],**{k:v for k,v in x.items() if k!='skip_rate'}))
 if not rows:print('nothing to summarize');return
 d=pd.DataFrame(rows);d.to_csv(root/'conditions.csv',index=False)
 m=d.groupby(['model','blocks','seed','kind','rate'],dropna=False)[['accuracy','mac_fraction','skipped_mean','skipped_sd','frac_ge4']].mean().reset_index()
 m.groupby(['model','blocks','kind','rate'],dropna=False).agg(n=('seed','count'),accuracy=('accuracy','mean'),accuracy_sd=('accuracy','std'),mac=('mac_fraction','mean'),skipped_sd=('skipped_sd','mean'),frac_ge4=('frac_ge4','mean')).reset_index().to_csv(root/'groups.csv',index=False)
 from scipy import stats
 pr=[]
 for (model,blocks),x in m.groupby(['model','blocks']):
  for p in RATES:
   a_=x[(x.kind=='pgate')&np.isclose(x.rate,p)].set_index('seed').accuracy;b_=x[(x.kind=='prand')&np.isclose(x.rate,p)].set_index('seed').accuracy;s=sorted(set(a_.index)&set(b_.index))
   if len(s)>1:dd=np.array([a_[k]-b_[k] for k in s]);se=dd.std(ddof=1)/np.sqrt(len(s));h=stats.t.ppf(.975,len(s)-1)*se;pr.append(dict(model=model,blocks=blocks,contrast='pgate-prand',rate=p,n=len(s),mean=dd.mean(),ci_low=dd.mean()-h,ci_high=dd.mean()+h))
 pd.DataFrame(pr).to_csv(root/'gate_vs_random.csv',index=False);print(pd.DataFrame(pr).round(2).to_string())

def main():
 p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 p.add_argument('--study',type=Path);p.add_argument('--output',type=Path);p.add_argument('--data',type=Path,default=Path('/home/jem/jem/data'))
 p.add_argument('--datasets',nargs='+',default=['cifar100']);p.add_argument('--methods',nargs='+',default=['resnet']);p.add_argument('--seeds',nargs='+',type=int,default=[0,4,42])
 p.add_argument('--batch',type=int,default=250);p.add_argument('--random-seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--device',default='auto');p.add_argument('--summarize',type=Path)
 a=p.parse_args()
 if a.summarize:summarize(a.summarize);return
 e.load_dependencies();a.output.mkdir(parents=True,exist_ok=True)
 device=e.torch.device(('cuda' if e.torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device);e.torch.backends.cudnn.benchmark=False
 runs=plan(a.study,a);print('planned',len(runs),'from',a.study,flush=True);cache={}
 for c in runs:
  dest=a.output/'runs'/c['run_id']
  if (dest/'result.json').exists():print('SKIP',c['run_id'],flush=True);continue
  if c['dataset'] not in cache:sa=e.args_parser().parse_args([]);sa.data=a.data;sa.output=a.output;cache[c['dataset']]=e.datasets(sa,c['dataset'])
  t0=time.time();rows,repro=evaluate(c,a,cache[c['dataset']],device,dest,a.study)
  f=next(r for r in rows if r['condition']=='full');gg=next(r for r in rows if r['condition']=='pgate_p0.3625');rr=[r['accuracy'] for r in rows if r['kind']=='prand' and r['rate']==.3625]
  print(f"DONE {c['run_id']} {time.time()-t0:.0f}s full {f['accuracy']:.2f} pgate.36 {gg['accuracy']:.2f} (MAC {gg['mac_fraction']:.3f}, skipped sd {gg['skipped_sd']:.2f}) prand.36 {sum(rr)/len(rr):.2f} repro {repro:.1e}",flush=True)
 print('done',flush=True)
if __name__=='__main__':main()
