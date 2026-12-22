#!/usr/bin/env python3
"""Checks the hand-derived backward passes of the compute_v1 report (memory+SD, LM-ResNet, Momentum ResNet, ConvNet-AIG straight-through gate, train-mode BN)
against autograd on a tiny float64 CPU example. Writes report_v1/data/backward_check.csv. Usage: CUDA_VISIBLE_DEVICES="" /home/jem/venvs/ml/bin/python compute_v1/report_v1/check_backward.py"""
import csv
from pathlib import Path
import torch;torch.manual_seed(0);T=torch.float64;B,C,H,n=3,4,5,5
Fs=[torch.nn.Conv2d(C,C,3,padding=1,bias=False).double() for _ in range(n)]
def F(l,x):return torch.tanh(Fs[l](x))
def vjp(l,x,d):
 with torch.enable_grad():x=x.detach().requires_grad_();return torch.autograd.grad(F(l,x),x,d)[0]
W=torch.randn(B,C,H,H,dtype=T)
def err(a,b):return float((a-b).abs().max()/(b.abs().max()+1e-30))
out={}
# ---- memory (previous read), with stochastic-depth mask b/s on the branch
x0=torch.randn(B,C,H,H,dtype=T).relu().requires_grad_();M0=torch.randn(B,C,H,H,dtype=T).requires_grad_()
ra=torch.randn(n,dtype=T,requires_grad=True);rb=torch.randn(n,dtype=T,requires_grad=True);sv=torch.tensor([1,.9,.8,.7,.6],dtype=T);bm=(torch.rand(n,B)<sv[:,None]).to(T)
def fwd():
 x=x0;M=M0;xs=[];Ms=[M0];a_=[]
 for l in range(n):
  e,b=ra[l].sigmoid(),rb[l].tanh();S=(1-b)*x+b*M;a=(bm[l]/sv[l])[:,None,None,None]*F(l,x)+S;Mn=(1-e)*M+e*x;xs.append(x);a_.append(a);x=a.relu();M=Mn;Ms.append(M)
 return x,xs,Ms,a_
x,xs,Ms,a_=fwd();L=(W*x).sum();gx0,gM0,gra,grb=torch.autograd.grad(L,[x0,M0,ra,rb])
with torch.no_grad():
 eta=ra.sigmoid();beta=rb.tanh();g=W.clone();mu=torch.zeros_like(W);dE=torch.zeros(n,dtype=T);dB=torch.zeros(n,dtype=T);dl_next=None
 for l in reversed(range(n)):
  d=(a_[l]>0).to(T)*g
  if l<n-1:mu=(1-eta[l+1])*mu+beta[l+1]*dl_next
  dB[l]=(d*(Ms[l]-xs[l])).sum();dE[l]=(mu*(xs[l]-Ms[l])).sum()
  g=vjp(l,xs[l],(bm[l]/sv[l])[:,None,None,None]*d)+(1-beta[l])*d+eta[l]*mu;dl_next=d
 muM0=(1-eta[0])*mu+beta[0]*dl_next
out['memory+SD dL/dx_1']=err(g,gx0);out['memory dL/dM_seed']=err(muM0,gM0);out['memory dL/d(raw eta)']=err(dE*eta*(1-eta),gra);out['memory dL/d(raw beta)']=err(dB*(1-beta**2),grb)
# ---- LM-ResNet
k=(torch.rand(n,dtype=T)*-.1).requires_grad_();xp0=torch.randn(B,C,H,H,dtype=T).requires_grad_()
x=x0;xp=xp0;xs=[];a_=[]
for l in range(n):a=F(l,x)+(1-k[l])*x+k[l]*xp;xs.append(x);a_.append(a);xp=x;x=a.relu()
L=(W*x).sum();gx0,gxp0,gk=torch.autograd.grad(L,[x0,xp0,k])
with torch.no_grad():
 g=W.clone();dk=torch.zeros(n,dtype=T);ds=[None]*(n+1);prevs=[xp0]+xs[:-1]
 for l in reversed(range(n)):
  d=(a_[l]>0).to(T)*g;ds[l]=d;dk[l]=(d*(prevs[l]-xs[l])).sum()
  g=vjp(l,xs[l],d)+(1-k[l])*d+(k[l+1]*ds[l+1] if l<n-1 else 0)
 gxp=k[0]*ds[0]
out['LM dL/dx_1']=err(g,gx0);out['LM dL/dx_0(prev)']=err(gxp,gxp0);out['LM dL/dk']=err(dk,gk)
# ---- Momentum
gam=.9;x=x0;v=torch.zeros_like(W);xs=[];a_=[]
for l in range(n):v=gam*v+(1-gam)*F(l,x);a=x+v;xs.append(x);a_.append(a);x=a.relu()
L=(W*x).sum();gx0,=torch.autograd.grad(L,[x0])
with torch.no_grad():
 g=W.clone();nu=torch.zeros_like(W);ds=[None]*n;gs=[None]*(n+1);gs[n]=W
 for l in reversed(range(n)):
  d=(a_[l]>0).to(T)*gs[l+1];nu=d+gam*nu;gs[l]=d+(1-gam)*vjp(l,xs[l],nu)
out['Momentum dL/dx_1']=err(gs[0],gx0)
# ---- ConvNet-AIG straight-through gate on one block
lg=torch.randn(B,2,dtype=T,requires_grad=True);G=-torch.log(-torch.log(torch.rand(B,2,dtype=T)));tau=1.;lam,t=2.,.7
y=((lg+G)/tau).softmax(1);hard=torch.nn.functional.one_hot(y.argmax(1),2).to(T);gs_=(hard-y.detach()+y)[:,1]
xin=x0.detach();Fx=F(0,xin).detach();a=gs_[:,None,None,None]*Fx+xin;L=(W*a.relu()).sum()+lam*(gs_.mean()-t)**2
glg,=torch.autograd.grad(L,[lg])
with torch.no_grad():
 d=(a>0).to(T)*W;dg=(d*Fx).flatten(1).sum(1)+lam*2*(gs_.mean()-t)/B;y1=y[:,1];man=torch.stack([-y[:,0]*y1,y1*(1-y1)],1)/tau*dg[:,None]
out['AIG dL/dlogits (ST)']=err(man,glg)
# ---- BatchNorm (train mode) cross-sample backward
bn=torch.nn.BatchNorm2d(C).double();bn.weight.data.uniform_(.5,1.5);z=torch.randn(B,C,H,H,dtype=T,requires_grad=True);L=(W*bn(z)).sum();gz,=torch.autograd.grad(L,[z])
with torch.no_grad():
 m=z.mean((0,2,3),keepdim=True);v=z.var((0,2,3),unbiased=False,keepdim=True);s=(v+bn.eps).sqrt();xh=(z-m)/s;dy=W*bn.weight[None,:,None,None]
 man=(dy-dy.mean((0,2,3),keepdim=True)-xh*(dy*xh).mean((0,2,3),keepdim=True))/s
out['BN dL/dz (batch stats)']=err(man,gz)
out['memory dL/d(eta_last) (must be 0)']=abs(float(dE[-1]))
D=Path(__file__).resolve().parent/'data';D.mkdir(exist_ok=True)
with open(D/'backward_check.csv','w',newline='') as f:w=csv.writer(f);w.writerow(['quantity','max_rel_error']);w.writerows([[k_,f'{v_:.1e}'] for k_,v_ in out.items()])
for k_,v_ in out.items():print(f'{k_:36s} {v_:.1e}')
