#!/usr/bin/env python3
"""Read-only collector of the compute_v1 results for the combined v3 report (copy of compute_v1/report_v1/collect.py, outputs redirected). Writes only into paper_full_v3/{data_compute,figs_compute,work}.
Reads result.json / summary CSVs of results_gate(_sd), results_sd, results_aig, results_shallow_b3, results_hist_b3, results_prev, results_depth_b10_prev.
The one computation: ConvNet-AIG checkpoints are evaluated on validation[2500:] (CPU) to get their realized gate rate / MACs (not logged in training).
Missing roots are skipped, so the script runs on partial results. Usage (from depth_memory_study/):
 CUDA_VISIBLE_DEVICES="" /home/jem/venvs/ml/bin/python paper_full_v3/collect.py"""
import json,math,statistics,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;CV=ROOT/"compute_v1";sys.path.insert(0,str(ROOT));sys.path.insert(0,str(CV))
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from scipy import stats
D=HERE/'data_compute';F=HERE/'figs_compute';W=HERE/'work'
for p in [D,F,W]:p.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':7,'axes.titlesize':7,'axes.labelsize':7,'legend.fontsize':6,'xtick.labelsize':6,'ytick.labelsize':6,'font.family':'serif','axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1})
COL={'resnet':'#4C4C4C','memory_fixed':'#1f77b4','memory_learned':'#d62728','lm_resnet':'#2ca02c','momentum':'#9467bd','aig':'#ff7f0e'}
LAB={'resnet':'ResNet','memory_fixed':'Mem-fixed','memory_learned':'Mem-learned','lm_resnet':'LM-ResNet','momentum':'Momentum','aig':'ConvNet-AIG'}
DSN={'cifar10':'CIFAR-10','cifar100':'CIFAR-100'}
def ok(c):return c['batch_size']==128 and not (c['method']=='memory_fixed' and (c.get('eta'),c.get('beta'))!=(.5,.5))
def runs(root):
 out=[]
 for f in sorted((root/'runs').glob('*/result.json')) if (root/'runs').exists() else []:
  r=json.loads(f.read_text());c=r['config']
  if 'test' in r and ok(c):out.append(dict(root=root.name,run_id=c['run_id'],dataset=c['dataset'],method=c['method'],seed=c['seed'],blocks=c['blocks_per_stage'],test=r['test']['accuracy'],test_loss=r['test'].get('loss',np.nan),val=r['validation']['accuracy'],epoch=r['selected_epoch'],hours=r['elapsed_seconds']/3600))
 return out
def tst(d):
 n=len(d);m=float(np.mean(d))
 if n<2:return dict(n=n,mean=m,sd=np.nan,ci_low=np.nan,ci_high=np.nan,p=np.nan,ci90_low=np.nan,ci90_high=np.nan,p_tost=np.nan,verdict='n<2')
 sd=float(np.std(d,ddof=1));se=sd/math.sqrt(n);t=stats.t
 if se==0:se=1e-12
 h=t.ppf(.975,n-1)*se;h9=t.ppf(.95,n-1)*se;pt=max(t.sf((m+.5)/se,n-1),t.cdf((m-.5)/se,n-1))
 return dict(n=n,mean=m,sd=sd,ci_low=m-h,ci_high=m+h,p=float(2*t.sf(abs(m)/se,n-1)),ci90_low=m-h9,ci90_high=m+h9,p_tost=pt,verdict='equivalent' if pt<.05 else ('different' if m-h9>0 or m+h9<0 else 'inconclusive'))
def paired(A,B,label,metric):
 rows=[]
 for (ds,ma,mb) in label:
  a={r['seed']:r[metric] for r in A if r['dataset']==ds and r['method']==ma};b={r['seed']:r[metric] for r in B if r['dataset']==ds and r['method']==mb}
  s=sorted(set(a)&set(b))
  if s:rows.append(dict(dataset=ds,a=ma,b=mb,metric=metric,seeds=' '.join(map(str,s)),**tst([a[k]-b[k] for k in s])))
 return rows
N={}
# ---------------- training results (B, C, references)
R={k:runs(v) for k,v in dict(core=ROOT/'results_prev',r62=ROOT/'results_depth_b10_prev',sd=CV/'results_sd',aig=CV/'results_aig',b3=CV/'results_shallow_b3',hist=CV/'results_hist_b3').items()}
for r in R['aig']:r['method']='aig'
allr=pd.DataFrame([x for v in R.values() for x in v]);allr.to_csv(D/'train_runs.csv',index=False)
if len(allr):allr.groupby(['root','dataset','method','blocks']).agg(n=('seed','count'),test_mean=('test','mean'),test_sd=('test','std'),val_mean=('val','mean'),val_sd=('val','std'),hours=('hours','mean')).reset_index().to_csv(D/'train_groups.csv',index=False)
pr=[]
for m in ['test','val']:
 for ds in ['cifar10','cifar100']:
  pr+=[dict(test_id='B: SD - core',**x) for x in paired(R['sd'],R['core'],[(ds,k,k) for k in ['resnet','memory_fixed','memory_learned']],m)]
  pr+=[dict(test_id='B: SD memory - SD ResNet',**x) for x in paired(R['sd'],R['sd'],[(ds,k,'resnet') for k in ['memory_fixed','memory_learned']],m)]
  pr+=[dict(test_id='B: AIG - core ResNet',**x) for x in paired(R['aig'],R['core'],[(ds,'aig','resnet')],m)]
  pr+=[dict(test_id='B: AIG - SD ResNet',**x) for x in paired(R['aig'],R['sd'],[(ds,'aig','resnet')],m)]
  pr+=[dict(test_id='C: R20 x - R20 ResNet',**x) for x in paired(R['b3']+R['hist'],R['b3'],[(ds,k,'resnet') for k in ['memory_fixed','memory_learned','lm_resnet','momentum']],m)]
  pr+=[dict(test_id='C: R20 x - R32 ResNet',**x) for x in paired(R['b3']+R['hist'],R['core'],[(ds,k,'resnet') for k in ['resnet','memory_fixed','memory_learned','lm_resnet','momentum']],m)]
pd.DataFrame(pr).to_csv(D/'paired_train.csv',index=False)
# coefficients (learned memory / LM k) at the selected checkpoint
co=[]
for root in [ROOT/'results_prev',CV/'results_shallow_b3',CV/'results_hist_b3',CV/'results_sd']:
 for f in sorted(root.glob('runs/*/selected/diagnostics/coefficients.csv')) if root.exists() else []:
  c=json.loads((f.parents[2]/'config.json').read_text())
  if ok(c) and c['method'] in ['memory_learned','lm_resnet']:co.append(pd.read_csv(f).assign(root=root.name,dataset=c['dataset'],method=c['method'],seed=c['seed'],blocks=c['blocks_per_stage']))
if co:co=pd.concat(co);co.to_csv(D/'coefficients.csv',index=False);co.groupby(['root','dataset','method','blocks','block'])[['eta','beta']].agg(['mean','std']).pipe(lambda d:d.set_axis(['_'.join(x) for x in d.columns],axis=1)).reset_index().to_csv(D/'coefficients_summary.csv',index=False)
# ---------------- MACs per architecture (conv + linear, batch 1)
import depth_memory_experiment as e;e.load_dependencies();import gate_eval as g
macs=[]
for bps,lab in [(3,'ResNet-20'),(5,'ResNet-32'),(10,'ResNet-62')]:
 c=dict(json.loads(next((ROOT/'results_prev'/'runs').glob('cifar100_resnet_b128_s0_*/config.json')).read_text()),blocks_per_stage=bps);net=e.build_model(c).eval()
 elig=[b for b in net.blocks if not b.entry];x=e.torch.zeros(1,3,32,32);tot=g.total_macs(net,x)
 _,rec=net(x,capture=True);br={r['block']:int(r['r'][0].numel()*(net.blocks[r['block']].conv1.in_channels*9+net.blocks[r['block']].conv2.in_channels*9)) for r in rec if not r['entry']}
 macs.append(dict(arch=lab,blocks_per_stage=bps,conv_linear_macs=tot,eligible_blocks=len(elig),eligible_branch_macs=sum(br.values()),parameters=sum(p.numel() for p in net.parameters())))
pd.DataFrame(macs).to_csv(D/'macs.csv',index=False)
# ---------------- ConvNet-AIG realized gate rate on validation[2500:]
aig=[]
if R['aig']:
 import aig_train as at
 sa=e.args_parser().parse_args([]);sa.data=Path('/home/jem/jem/data');sa.output=W;cache={}
 for r in R['aig']:
  run=CV/'results_aig'/'runs'/r['run_id'];ck=e.tensor_load(run/'best.pt');c=ck['config']
  if c['dataset'] not in cache:cache[c['dataset']]=e.datasets(sa,c['dataset'])
  raw,test,ti,vi=cache[c['dataset']];ev=e.ImageSubset(raw,vi[2500:],c['dataset'])
  net=at.build_model(c);net.load_state_dict(ck['model']);net.eval();elig=[b for b in net.blocks if not b.entry];open_=np.zeros(len(elig));cor=0;n=0
  _,rec=net(e.torch.zeros(1,3,32,32),capture=True);br=np.array([r_['r'][0].numel()*(net.blocks[r_['block']].conv1.in_channels*9+net.blocks[r_['block']].conv2.in_channels*9) for r_ in rec if not r_['entry']],float)
  tot=g.total_macs(net,e.torch.zeros(1,3,32,32))
  with e.torch.no_grad():
   for x,y,_ in e.loader(ev,250,0):
    z=net(x);cor+=int((z.argmax(1)==y).sum());n+=len(y);open_+=np.array([float(b.last_gate.sum()) for b in elig])
  rate=open_/n;aig.append(dict(run_id=r['run_id'],dataset=c['dataset'],seed=c['seed'],eval_accuracy=100*cor/n,mean_open=float(rate.mean()),mac_fraction=float(1-((1-rate)*br).sum()/tot),**{f'open_b{b.index}':float(v) for b,v in zip(elig,rate)}))
pd.DataFrame(aig).to_csv(D/'aig_eval.csv',index=False)
# ---------------- A (and A on SD checkpoints): copy summaries + per-block rates
for tag,root in [('gate',CV/'results_gate'),('gate_sd',CV/'results_gate_sd')]:
 s=root/'summary'
 for f in ['groups.csv','primary_gate_vs_random.csv','oracle_vs_random.csv','secondary_memory_vs_resnet_drop.csv']:
  if (s/f).exists():pd.read_csv(s/f).to_csv(D/f'{tag}_{f}',index=False)
 rr=[]
 for f in sorted(root.glob('runs/*/result.json')):
  r=json.loads(f.read_text());c=r['config']
  for x in r['conditions']:
   if x['condition'] in ['ema_p0.25','prev_p0.25','oracle_p0.25','ema_p0.5']:rr+=[dict(dataset=c['dataset'],method=c['method'],seed=c['seed'],condition=x['condition'],block=int(k),rate=v) for k,v in x['skip_rate'].items()]
  for k,v in r['rankings'].get('lesion_drop',{}).items():rr.append(dict(dataset=c['dataset'],method=c['method'],seed=c['seed'],condition='lesion_drop',block=int(k),rate=v))
  rr.append(dict(dataset=c['dataset'],method=c['method'],seed=c['seed'],condition='repro_max_abs',block=-1,rate=r['repro_max_abs']))
 pd.DataFrame(rr).to_csv(D/f'{tag}_blocks.csv',index=False)
# ---------------- figures
def gfig(tag,name):
 p=D/f'{tag}_groups.csv'
 if not p.exists():return
 G=pd.read_csv(p);fig,ax=plt.subplots(1,2,figsize=(3.4,2.3),sharey=False)
 MK={'ema':('o','-'),'prev':('s','-'),'oracle':('^',':'),'random_ema':('o','--'),'late':('v','none'),'distributed':('D','none'),'simrank':('P','none'),'lesionrank':('X','none')}
 GL={'ema':'EMA gate','prev':'prev gate','oracle':'oracle','random_ema':'random (=EMA rate)','late':'static late','distributed':'static distrib.','simrank':'sim-rank','lesionrank':'lesion-rank'}
 for a,ds in zip(ax,['cifar10','cifar100']):
  full=G[(G.dataset==ds)&(G.gate=='none')]
  for m,col in [('resnet',COL['resnet']),('memory_learned',COL['memory_learned'])]:
   for gate,(mk,ls) in MK.items():
    d=G[(G.dataset==ds)&(G.method==m)&(G.gate==gate)].sort_values('mac_fraction_mean')
    if len(d):a.plot(d.mac_fraction_mean,d.accuracy_mean,marker=mk,ls=ls,ms=2.5,color=col,alpha=1 if m=='memory_learned' else .55,label=GL[gate] if m=='resnet' else None)
   f=full[full.method==m]
   if len(f):a.plot([1],f.accuracy_mean,'*',ms=5,color=col)
  a.set_title(DSN[ds]);a.set_xlabel('MACs (fraction of full)')
 ax[0].set_ylabel('val. accuracy (%)');fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.0),handletextpad=.2,columnspacing=.6)
 fig.tight_layout(pad=.3,rect=(0,0,1,.83));fig.savefig(F/name,dpi=300);plt.close(fig)
gfig('gate','fig_gate_tradeoff.png');gfig('gate_sd','fig_gate_sd_tradeoff.png')
p=D/'gate_primary_gate_vs_random.csv'
if p.exists():
 P_=pd.read_csv(p);fig,ax=plt.subplots(figsize=(3.4,1.9));xs=[];lab=[]
 for i,(ds,m) in enumerate([(d,m) for d in ['cifar10','cifar100'] for m in ['resnet','memory_fixed','memory_learned']]):
  for j,(gate,rate) in enumerate([(gg,rr) for gg in ['ema','prev'] for rr in [.1,.25,.5]]):
   r=P_[(P_.dataset==ds)&(P_.method==m)&(P_.gate==gate)&(P_.rate==rate)]
   if len(r):x=i+(j-2.5)*.12;ax.errorbar(x,r['mean'].iloc[0],yerr=[[r['mean'].iloc[0]-r.ci_low.iloc[0]],[r.ci_high.iloc[0]-r['mean'].iloc[0]]],fmt='o' if gate=='ema' else 's',ms=2,capsize=1,color=plt.cm.viridis(rate*1.6),mfc='w' if gate=='prev' else None)
  lab.append(('C10 ' if ds=='cifar10' else 'C100 ')+{'resnet':'Res','memory_fixed':'MemF','memory_learned':'MemL'}[m])
 ax.axhline(0,color='k',lw=.5);ax.set_xticks(range(6),lab,fontsize=5.5,rotation=20);ax.set_ylabel('gate − random (pp)');fig.tight_layout(pad=.3);fig.savefig(F/'fig_gate_vs_random.png',dpi=300);plt.close(fig)
pt=pd.DataFrame(pr)
if len(allr):
 fig,ax=plt.subplots(1,2,figsize=(3.4,2.0))
 for a,ds in zip(ax,['cifar10','cifar100']):
  pts=[]
  for root,arch in [('results_shallow_b3',20),('results_hist_b3',20),('results_prev',32),('results_depth_b10_prev',62)]:
   for m in ['resnet','memory_fixed','memory_learned','lm_resnet','momentum']:
    d=allr[(allr.root==root)&(allr.dataset==ds)&(allr.method==m)]
    if len(d):pts.append((arch,m,d.test.mean(),d.test.std(),len(d)))
  for m in ['resnet','memory_fixed','memory_learned','lm_resnet','momentum']:
   q=sorted([x for x in pts if x[1]==m]);off={'resnet':0,'memory_fixed':-.8,'memory_learned':.8,'lm_resnet':-1.6,'momentum':1.6}[m]
   if q:a.errorbar([x[0]+off for x in q],[x[2] for x in q],[x[3] for x in q],fmt='o-',ms=2.5,capsize=1.2,color=COL[m],label=LAB[m])
  a.set_title(DSN[ds]);a.set_xticks([20,32,62]);a.set_xlabel('depth (layers)')
 ax[0].set_ylabel('test acc. (%)');fig.legend(*ax[1].get_legend_handles_labels(),frameon=False,ncol=5,loc='upper center',bbox_to_anchor=(.5,1.0),handletextpad=.2,columnspacing=.6)
 fig.tight_layout(pad=.3,rect=(0,0,1,.88));fig.savefig(F/'fig_depth_curve.png',dpi=300);plt.close(fig)
print('written',sorted(x.name for x in D.iterdir()),sorted(x.name for x in F.iterdir()))
