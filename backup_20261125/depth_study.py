#!/usr/bin/env python3
"""Depth scaling: unchanged core training at deeper backbones, method subset only.
Same protocol as the core study (100 epochs, LR .1 cosine, batch 128). One results root per depth,
because blocks_per_stage is part of each root's study.json. Original source/hash is unchanged.
Example: depth_study.py --blocks-per-stage 10 --output results_depth_b10 --run"""
import sys
import depth_memory_experiment as e
from runtime_support import install

DEFAULTS=dict(methods=['resnet','memory_fixed','memory_learned'],datasets=['cifar100'],batches=['128'])

def main():
 argv=sys.argv[1:];methods=DEFAULTS['methods']
 if '--methods' in argv:
  i=argv.index('--methods');j=i+1
  while j<len(argv) and not argv[j].startswith('--'):j+=1
  methods=argv[i+1:j];argv=argv[:i]+argv[j:]
 if '--blocks-per-stage' not in argv or '--output' not in argv:raise SystemExit('Pass --blocks-per-stage N and a new --output root per depth')
 if not set(methods)<={'plain','resnet','two_skip','memory_fixed','memory_learned'}:raise SystemExit(f'Unknown methods {methods}')
 if '--datasets' not in argv:argv+=['--datasets',*DEFAULTS['datasets']]
 if '--batches' not in argv:argv+=['--batches',*DEFAULTS['batches']]
 original=e.make_plan
 def make_plan(a):
  # Fixed-memory core setting only (eta=beta=.5); suite core never includes the sweep.
  return [c for c in original(a) if c['method'] in methods]
 e.make_plan=make_plan
 if '--run' in argv:install();argv+=['--resume','--retry-failed','--workers','0']
 sys.argv=[sys.argv[0],'--suite','core',*argv]
 e.main()
if __name__=='__main__':main()
