#!/usr/bin/env python3
"""Train the converged learned-memory pattern as a FIXED architecture, from scratch, on new seeds.
The pattern is the seed-mean (eta, beta) per eligible block of the core memory_learned b128 runs
(--pattern-from dataset), rounded to 2 decimals, read from --source at plan time and stored in each config.
Methods: resnet and memory_learned (fresh controls on the same new seeds),
memory_pattern (all eligible blocks fixed to the pattern), memory_pattern_stage3 (pattern in the last
stage only; elsewhere beta=0, i.e. shortcut S=x exactly as ResNet).
Coefficients ramp linearly per epoch from the learned initialization (eta_init, beta_init) to the pattern over
--ramp-epochs (default 20, matching how fast the learned runs got there), then stay fixed. Without the ramp the
final-stage S~2x-M doubles activations per block and training collapses at LR .1 (seen in a 1-epoch smoke test).
New seeds avoid confirming the pattern on the runs it was derived from.
Example: pattern_study.py --output results_pattern --run"""
import sys,glob,hashlib,statistics,argparse,json
from pathlib import Path
import depth_memory_experiment as e
from runtime_support import install

ORIGINAL_BUILD=e.build_model
FORMULAS=dict(e.FORMULAS,memory_pattern='Fixed per-block (eta_l,beta_l) = seed-mean learned values of core memory_learned b128 runs; otherwise memory_fixed equations',memory_pattern_stage3='Pattern in final stage only; other eligible blocks beta=0 (S=x)',pattern_note='CIFAR-100 learned pattern drives final-stage S toward 2x-M (eta->0, beta->-1)',pattern_ramp='coef(epoch)=init+min(1,epoch/ramp_epochs)*(target-init), epoch zero-based, constant within an epoch')
METHODS=['resnet','memory_learned','memory_pattern','memory_pattern_stage3']
CURRENT=None

def code_hash():
 return hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes() for f in ['pattern_study.py','depth_memory_experiment.py'])).hexdigest()

def learned_pattern(source,dataset):
 import csv
 files=sorted(glob.glob(str(source/'runs'/f'{dataset}_memory_learned_b128_s*'/'selected/diagnostics/coefficients.csv')))
 if not files:raise SystemExit(f'No learned coefficients under {source} for {dataset}')
 by={}
 for f in files:
  for r in csv.DictReader(open(f)):by.setdefault(int(r['block']),[]).append((float(r['eta']),float(r['beta'])))
 return [[b,round(statistics.mean(v[0] for v in vv),2),round(statistics.mean(v[1] for v in vv),2)] for b,vv in sorted(by.items())],len(files)

def set_coefficients(net,c,epoch):
 n=c['blocks_per_stage'];w=min(1.,epoch/c['ramp_epochs']) if c['ramp_epochs'] else 1.
 for block,eta,beta in c['pattern']:
  b=net.blocks[block]
  if b.entry:raise RuntimeError('Pattern addresses a stage-entry block')
  if c['method']=='memory_pattern_stage3' and block//n!=2:b.fixed_eta.fill_(.5);b.fixed_beta.fill_(0.);continue
  b.fixed_eta.fill_(c['eta_init']+w*(eta-c['eta_init']));b.fixed_beta.fill_(c['beta_init']+w*(beta-c['beta_init']))

def build_model(c):
 global CURRENT
 if not c['method'].startswith('memory_pattern'):return ORIGINAL_BUILD(c)
 # Built at the final pattern; training sets the epoch's ramped values via the train-subset hook below.
 net=ORIGINAL_BUILD(c);set_coefficients(net,dict(c,ramp_epochs=0),0);CURRENT=(net,c);return net

class ImageSubset(e.ImageSubset):
 # training_run builds one train subset at the start of every epoch; use it as the per-epoch hook.
 def __init__(self,raw,indices,dataset,train=False,seed=0,epoch=0):
  super().__init__(raw,indices,dataset,train,seed,epoch)
  if train and CURRENT:set_coefficients(*CURRENT,epoch)

def main():
 pre=argparse.ArgumentParser(add_help=False);pre.add_argument('--source',type=Path,default=Path('results'));pre.add_argument('--pattern-from',default='cifar100')
 pre.add_argument('--ramp-epochs',type=int,default=20);pre.add_argument('--methods',nargs='+',default=METHODS,choices=METHODS);own,argv=pre.parse_known_args()
 if '--output' not in argv:raise SystemExit('Pass a new --output root, e.g. results_pattern')
 if '--seeds' not in argv:argv+=['--seeds','1','2','3','5','7']
 if '--datasets' not in argv:argv+=['--datasets','cifar100']
 pattern,count=learned_pattern(own.source,own.pattern_from)
 def make_plan(a):
  if a.blocks_per_stage!=5:raise SystemExit('Pattern was learned on the 5-blocks-per-stage backbone')
  source_read=json.loads((own.source/'study.json').read_text()).get('memory_read','updated')
  if source_read!=a.memory_read:raise SystemExit(f'Pattern from a {source_read}-read study; pass --memory-read {source_read}')
  base=e.scientific_config(a);out=[]
  for dataset in a.datasets:
   for method in own.methods:
    for seed in a.seeds:
     c=e.run_config(base,method,dataset=dataset,batch_size=128,seed=seed,eta=None,beta=None)
     if method=='memory_learned':c.update(eta=a.eta_init,beta=a.beta_init)
     if method.startswith('memory_pattern'):c.update(pattern=pattern,ramp_epochs=own.ramp_epochs,eta_init=a.eta_init,beta_init=a.beta_init,pattern_source=dict(root=str(own.source.resolve()),dataset=own.pattern_from,runs=count,statistic='seed mean, rounded 2dp'))
     c['run_id']=f"{dataset}_{method}_b128_s{seed}_{e.digest(c)[:12]}";out.append(c)
  if a.run_id:out=[c for c in out if c['run_id']==a.run_id]
  return out
 e.make_plan=make_plan;e.build_model=build_model;e.ImageSubset=ImageSubset;e.FORMULAS=FORMULAS;e.source_hash=code_hash
 print('Pattern (block, eta, beta):',pattern,flush=True)
 if '--run' in argv:install();argv+=['--resume','--retry-failed','--workers','0']
 sys.argv=[sys.argv[0],'--suite','core',*argv]
 e.main()
if __name__=='__main__':main()
