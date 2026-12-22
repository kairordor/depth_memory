#!/usr/bin/env python3
"""Regenerate summaries and PNG graphs; matplotlib required; never trains."""
import argparse,csv,json
from pathlib import Path
import depth_memory_experiment as e

def read(path):
 if not path.exists():return []
 with path.open() as f:return list(csv.DictReader(f))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results'));a=p.parse_args()
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 e.summary(a.output);dest=a.output/'plots';dest.mkdir(parents=True,exist_ok=True)
 def finish(fig,path):
  fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)
 groups=read(a.output/'summary/groups.csv')
 for dataset in sorted({r['dataset'] for r in groups}):
  fig,ax=plt.subplots(figsize=(8,5))
  core=[r for r in groups if r['dataset']==dataset and (r['method']!='memory_fixed' or (float(r['eta'])==.5 and float(r['beta'])==.5))]
  for method in sorted({r['method'] for r in core}):
   rr=sorted([r for r in core if r['method']==method],key=lambda r:int(r['batch_size']))
   ax.errorbar([int(r['batch_size']) for r in rr],[float(r['test_accuracy_mean']) for r in rr],yerr=[float(r['test_accuracy_sample_sd'] or 0) for r in rr],marker='o',capsize=3,label=method)
  ax.set(xlabel='Training batch size',ylabel='Test accuracy (%)',title=f'{dataset}: completed seeds, mean ± sample SD');ax.legend(fontsize=8);finish(fig,dest/f'{dataset}_core_accuracy.png')
  fixed=[r for r in groups if r['dataset']==dataset and r['method']=='memory_fixed']
  for batch in sorted({r['batch_size'] for r in fixed}):
   rr=[r for r in fixed if r['batch_size']==batch];etas=sorted({float(r['eta']) for r in rr});betas=sorted({float(r['beta']) for r in rr})
   matrix=[[float('nan')]*len(betas) for _ in etas]
   for r in rr:matrix[etas.index(float(r['eta']))][betas.index(float(r['beta']))]=float(r['validation_accuracy_mean'])
   fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(matrix,aspect='auto');fig.colorbar(im,ax=ax,label='Mean validation accuracy (%)')
   ax.set(xticks=range(len(betas)),xticklabels=betas,yticks=range(len(etas)),yticklabels=etas,xlabel='beta',ylabel='eta',title=f'{dataset}, batch {batch}: completed fixed settings')
   finish(fig,dest/f'{dataset}_b{batch}_validation_sweep.png')
 for result in sorted((a.output/'runs').glob('*/result.json')):
  run=result.parent;c=json.loads(result.read_text())['config'];out=dest/c['run_id'];out.mkdir(exist_ok=True)
  history=read(run/'history.csv');fig,axes=plt.subplots(1,2,figsize=(10,4))
  for split in ['train','validation']:
   for ax,metric in zip(axes,['accuracy','loss']):ax.plot([int(r['epoch']) for r in history],[float(r[f'{split}_{metric}']) for r in history],label=split);ax.set(xlabel='Epoch',ylabel=metric);ax.legend()
  finish(fig,out/'learning.png')
  rows=read(run/'selected/diagnostics/behavior_blocks.csv')
  for metrics,name in [(['input_rms','residual_rms','shortcut_rms','output_rms'],'branch_rms'),(['activation_added_fraction','activation_removed_fraction'],'activation_changes'),(['memory_input_cosine','memory_norm_ratio','memory_magnitude_decreased_fraction'],'memory_behavior')]:
   fig,ax=plt.subplots(figsize=(8,4));anyline=False
   for metric in metrics:
    rr=[r for r in rows if r.get(metric) not in (None,'')]
    if rr:ax.plot([int(r['block']) for r in rr],[float(r[metric]) for r in rr],marker='.',label=metric);anyline=True
   if anyline:ax.set(xlabel='Block index',title='Selected checkpoint');ax.legend(fontsize=7);finish(fig,out/f'{name}.png')
   else:plt.close(fig)
  if c['method'].startswith('memory'):
   fig,axes=plt.subplots(1,2,figsize=(10,4));trajectories={}
   for file in sorted((run/'epochs').glob('*/coefficients.csv')):
    for row in read(file):trajectories.setdefault(int(row['block']),[]).append((int(file.parent.name),float(row['eta']),float(row['beta'])))
   for block,rr in trajectories.items():
    for j,ax in enumerate(axes):ax.plot([r[0] for r in rr],[r[j+1] for r in rr],label=str(block),alpha=.7)
   axes[0].set(xlabel='Epoch',ylabel='eta');axes[1].set(xlabel='Epoch',ylabel='beta');axes[1].legend(title='Block',fontsize=6,ncol=3);finish(fig,out/'coefficients.png')
   effects=read(run/'selected/interventions/effects.csv')
   if effects:
    fig,ax=plt.subplots(figsize=(11,4));ax.bar(range(len(effects)),[float(r['delta_accuracy_pp']) for r in effects]);ax.axhline(0,color='black',linewidth=.5);ax.set(xticks=range(len(effects)),xticklabels=[f"{r['kind']} / {r['block']}" for r in effects],ylabel='Accuracy change (percentage points)',title='Validation interventions: -1 means all eligible blocks');ax.tick_params(axis='x',labelrotation=75);finish(fig,out/'interventions.png')
 print('Plots:',dest)
if __name__=='__main__':main()
