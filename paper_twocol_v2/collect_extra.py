#!/usr/bin/env python3
"""Read-only extra numbers for the v2 draft: per-run train/val/test accuracy and loss at the selected epoch (depth + batch analysis)."""
import json,csv,sys,glob
from pathlib import Path
R=Path(sys.argv[1] if len(sys.argv)>1 else '.');O=R/'paper_twocol_v2/data';O.mkdir(parents=True,exist_ok=True);rows=[]
for st,depth in [('results_prev',32),('results_depth_b10_prev',62),('results_depth_b18_prev',110)]:
 for p in sorted(glob.glob(str(R/st/'runs/*/result.json'))):
  r=json.load(open(p));c=r['config'];h=list(csv.DictReader(open(Path(p).parent/'history.csv')));e=r['selected_epoch'];hs=h[e-1];last=h[-1]
  tp=list(csv.DictReader(open(Path(p).parent/'selected/test_predictions.csv')));wrong=[float(t['true_probability']) for t in tp if t['label']!=t['prediction']];right=[float(t['true_probability']) for t in tp if t['label']==t['prediction']]
  rows.append(dict(study=st,depth=depth,dataset=c['dataset'],method=c['method'],batch=c['batch_size'],seed=c['seed'],selected_epoch=e,train_acc_sel=float(hs['train_accuracy']),train_loss_sel=float(hs['train_loss']),val_acc=r['validation']['accuracy'],test_acc=r['test']['accuracy'],test_loss=r['test']['loss'],train_acc_last=float(last['train_accuracy']),steps_per_epoch=-(-45000//c['batch_size']),p_true_wrong=sum(wrong)/len(wrong),p_true_right=sum(right)/len(right)))
with open(O/'per_run_fit.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),'rows ->',O/'per_run_fit.csv')
