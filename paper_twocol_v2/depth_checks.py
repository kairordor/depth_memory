#!/usr/bin/env python3
"""Read-only checks of the depth overconfidence hypothesis (CIFAR-100, batch 128, depths 32/62/110, resnet/memory_fixed/memory_learned).
Per checkpoint (best.pt): test accuracy (must match result.json), logit norm, max-softmax confidence, ECE (15 bins), NLL; temperature T fitted on the
validation split (grid, NLL) and test NLL/ECE after scaling; per eligible block: input-norm growth |x_l+1|/|x_l| and, for memory models,
deviation ratio |x_l+1 - M_l| / |x_l - M_l-1| (per-image norms, mean of ratios). Nothing is written into results folders.
Usage (in screen): /home/jem/venvs/ml/bin/python paper_twocol_v2/depth_checks.py /home/jem/experiments/depth_memory_study"""
import sys,json,glob,math,csv,time
from pathlib import Path
R=Path(sys.argv[1] if len(sys.argv)>1 else '.');sys.path.insert(0,str(R));import depth_memory_experiment as e;e.load_dependencies();torch=e.torch;F=e.F
O=R/'paper_twocol_v2/data';dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(3)
import torchvision as tv
raw=tv.datasets.CIFAR100('/home/jem/jem/data',train=True);test=tv.datasets.CIFAR100('/home/jem/jem/data',train=False)
def ece(p,y,nb=15):
 conf,pred=p.max(1);ok=(pred==y).float();b=torch.clamp((conf*nb).long(),max=nb-1);return float(sum((b==i).float().mean()*abs(ok[b==i].mean()-conf[b==i].mean()) for i in range(nb) if (b==i).any()))
def run(model,ds,blocks=False):
 dl=e.loader(ds,200,2);Z=[];Y=[];st={}
 with torch.no_grad():
  for x,y,_ in dl:
   x=x.to(dev);z,rec=model(x,capture=True) if blocks else (model(x),None);Z.append(z.float().cpu());Y.append(y)
   if blocks:
    for r in rec:
     if r['entry']:continue
     n=lambda t:t.float().flatten(1).norm(dim=1);k=r['block'];a=st.setdefault(k,dict(stage=r['stage'],g=0.,d=0.,n=0))
     a['g']+=float((n(r['out'])/n(r['x']).clamp_min(1e-12)).sum());a['n']+=len(y)
     if r['mem_after'] is not None:a['d']+=float((n(r['out']-r['mem_after'])/n(r['x']-r['mem_before']).clamp_min(1e-12)).sum())
     else:a['d']=float('nan')
    del rec
 return torch.cat(Z),torch.cat(Y),st
rows=[];brows=[];t0=time.time()
for st_,depth in [('results_prev',32),('results_depth_b10_prev',62),('results_depth_b18_prev',110)]:
 split=json.load(open(R/st_/'splits/cifar100.json'));val=e.ImageSubset(raw,split['validation_indices'],'cifar100');te=e.ImageSubset(test,range(len(test)),'cifar100')
 for m in ['resnet','memory_fixed','memory_learned']:
  for d in sorted(glob.glob(str(R/st_/f'runs/cifar100_{m}_b128_s*'))):
   d=Path(d)
   if not (d/'result.json').exists():continue
   res=json.load(open(d/'result.json'));ck=e.tensor_load(d/'best.pt');c=ck['config'];model=e.build_model(c).to(dev);model.load_state_dict(ck['model']);model.eval()
   zv,yv,_=run(model,val);zt,yt,bs=run(model,te,True);pt=zt.softmax(1)
   acc=100*float((zt.argmax(1)==yt).float().mean());nll=float(F.cross_entropy(zt,yt))
   Ts=torch.exp(torch.linspace(math.log(.25),math.log(8),400));vn=torch.stack([F.cross_entropy(zv/T,yv) for T in Ts]);T=float(Ts[vn.argmin()])
   rows.append(dict(depth=depth,method=m,seed=c['seed'],test_acc=acc,test_acc_result=res['test']['accuracy'],nll=nll,ece=ece(pt,yt),conf=float(pt.max(1)[0].mean()),logit_norm=float(zt.norm(dim=1).mean()),logit_std=float(zt.std(1).mean()),T=T,nll_T=float(F.cross_entropy(zt/T,yt)),ece_T=ece((zt/T).softmax(1),yt),val_nll=float(F.cross_entropy(zv,yv)),val_nll_T=float(vn.min())))
   for k,a in sorted(bs.items()):brows.append(dict(depth=depth,method=m,seed=c['seed'],block=k,stage=a['stage'],norm_growth=a['g']/a['n'],dev_ratio=a['d']/a['n'] if a['n'] and not math.isnan(a['d']) else float('nan')))
   r=rows[-1];print(f"{depth} {m} s{c['seed']} acc {acc:.2f} (result {r['test_acc_result']:.2f}) nll {nll:.3f} T {T:.2f} nll_T {r['nll_T']:.3f} ece {r['ece']:.3f}->{r['ece_T']:.3f} |z| {r['logit_norm']:.1f} [{time.time()-t0:.0f}s]",flush=True)
   del model,ck;torch.cuda.empty_cache() if dev.type=='cuda' else None
for n,rr in [('depth_checks.csv',rows),('depth_checks_blocks.csv',brows)]:
 with open(O/n,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
print('DONE',len(rows),'checkpoints ->',O/'depth_checks.csv',flush=True)
