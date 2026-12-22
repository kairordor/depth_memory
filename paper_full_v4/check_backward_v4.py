#!/usr/bin/env python3
"""Hand-derived gradients of the v4 methods against autograd (float64, CPU, synthetic; touches no results). Writes paper_full_v4/data_v4/backward_check_v4.csv.
(1) bounded read beta = sigmoid(rho_b): dL/drho_b = beta(1-beta) <delta, M_prev - x>, dL/drho_e = eta(1-eta) <mu, x - M_prev>, mu recursion.
(2) drop without inverted scaling: g_l = m J^T delta + delta (ResNet shortcut).
(3) MoD-style router: r~ = 2 sigm(l) m F(x), l = w.GAP(x) + c: dL/dl_b = 2 s(1-s) m_b <delta_b, F_b>, dL/dw = sum_b dL/dl_b GAP(x_b), dL/dc = sum_b dL/dl_b.
(4) smoothness penalty Omega = lam/P sum_pairs mean_b ||r_l - r_{l-1}||^2/||x_l||^2: gradients w.r.t. r_l and x_l.
Usage: /home/jem/venvs/ml/bin/python paper_full_v4/check_backward_v4.py"""
import torch,pandas as pd
from pathlib import Path
torch.manual_seed(0);dt=torch.float64;Bn,C,Hh=4,3,5;rows=[]
def rel(a,b):return float((a-b).abs().max()/(b.abs().max()+1e-30))
def branch(k):
 W1=torch.randn(C,C,3,3,dtype=dt)*.3;W2=torch.randn(C,C,3,3,dtype=dt)*.3
 return lambda x:torch.nn.functional.conv2d(torch.relu(torch.nn.functional.conv2d(x,W1,padding=1)),W2,padding=1)
Fs=[branch(k) for k in range(4)];x0=torch.rand(Bn,C,Hh,Hh,dtype=dt);P0=torch.rand(Bn,C,Hh,Hh,dtype=dt);Y=torch.randn(Bn,C,Hh,Hh,dtype=dt)
def loss(z):return ((z*Y).sum((1,2,3))**2).mean()/10
# (1) bounded read: stage with entry memory P0, 4 eligible blocks
rb=torch.randn(4,dtype=dt,requires_grad=True);re=torch.randn(4,dtype=dt,requires_grad=True)
beta=torch.sigmoid(rb);eta=torch.sigmoid(re);x=x0;M=P0;A=[];X=[];Mp=[]
for l in range(4):
 X.append(x);Mp.append(M);a=Fs[l](x)+(1-beta[l])*x+beta[l]*M;a.retain_grad();A.append(a);M=(1-eta[l])*M+eta[l]*x;x=torch.relu(a)
L=loss(x);L.backward();d=[a.grad for a in A];mu=[None]*4;mu[3]=torch.zeros_like(x0)
for l in range(2,-1,-1):mu[l]=(1-eta[l+1])*mu[l+1]+beta[l+1]*d[l+1]
gb=torch.stack([beta[l]*(1-beta[l])*(d[l]*(Mp[l]-X[l])).sum() for l in range(4)]).detach();ge=torch.stack([eta[l]*(1-eta[l])*(mu[l]*(X[l]-Mp[l])).sum() for l in range(4)]).detach()
rows+=[dict(quantity='bounded read: dL/d rho_beta (sigmoid)',max_rel_error=rel(gb,rb.grad)),dict(quantity='bounded read: dL/d rho_eta (mu recursion)',max_rel_error=rel(ge,re.grad)),dict(quantity='bounded read: last-block dL/d eta = 0',max_rel_error=float(re.grad[3].abs()))]
# (2)+(3) drop without inverted scaling, MoD router
w=torch.randn(C,dtype=dt,requires_grad=True);c=torch.randn(1,dtype=dt,requires_grad=True);xin=x0.clone().requires_grad_(True);m=torch.tensor([1.,0.,1.,1.],dtype=dt)
F=Fs[0](xin);lg=xin.mean((2,3))@w+c;s=torch.sigmoid(lg);a=(2*s*m)[:,None,None,None]*F+xin;a.retain_grad();L=loss(torch.relu(a));L.backward();dl=a.grad
dlg=(2*s*(1-s)*m*(dl*F).sum((1,2,3))).detach();gw=(dlg[:,None]*xin.detach().mean((2,3))).sum(0);gc=dlg.sum()
xv=x0.clone().requires_grad_(True);Fv=Fs[0](xv);jt=torch.autograd.grad(Fv,xv,((2*s*m)[:,None,None,None]*dl).detach())[0]
gx=jt+dl+(dlg[:,None]*w.detach()[None,:])[:,:,None,None].expand_as(x0)/(Hh*Hh)
rows+=[dict(quantity='router: dL/dw',max_rel_error=rel(gw,w.grad)),dict(quantity='router: dL/dc',max_rel_error=rel(gc,c.grad)),dict(quantity='router + unscaled drop: g_l = 2s m J^T delta + delta + w dL/dl / HW',max_rel_error=rel(gx,xin.grad))]
# (4) smoothness penalty over 3 consecutive unprotected blocks
lam=.1;r=[torch.randn(Bn,C,Hh,Hh,dtype=dt,requires_grad=True) for _ in range(3)];xs=[(torch.rand(Bn,C,Hh,Hh,dtype=dt)+.1).requires_grad_(True) for _ in range(3)]
terms=[((r[l]-r[l-1]).flatten(1).square().sum(1)/xs[l].flatten(1).square().sum(1)).mean() for l in (1,2)];Om=lam*torch.stack(terms).mean();Om.backward();Pn=2
def nx(l):return xs[l].detach().flatten(1).square().sum(1)[:,None,None,None]
hr=[];hx=[]
for l in range(3):
 g=torch.zeros_like(r[0])
 if l>=1:g+=2*lam/(Pn*Bn)*(r[l]-r[l-1]).detach()/nx(l)
 if l<=1:g-=2*lam/(Pn*Bn)*(r[l+1]-r[l]).detach()/nx(l+1)
 hr.append(g)
 hx.append(torch.zeros_like(r[0]) if l==0 else -2*lam/(Pn*Bn)*(r[l]-r[l-1]).detach().flatten(1).square().sum(1)[:,None,None,None]/nx(l)**2*xs[l].detach())
rows+=[dict(quantity='smoothness: dOmega/dr_l',max_rel_error=max(rel(hr[l],r[l].grad) for l in range(3))),dict(quantity='smoothness: dOmega/dx_l (denominator)',max_rel_error=max(rel(hx[l],xs[l].grad) for l in (1,2)))]
o=Path(__file__).resolve().parent/'data_v4';o.mkdir(exist_ok=True);d=pd.DataFrame(rows);d['max_rel_error']=d.max_rel_error.map(lambda v:f'{v:.1e}');d.to_csv(o/'backward_check_v4.csv',index=False);print(d.to_string())
