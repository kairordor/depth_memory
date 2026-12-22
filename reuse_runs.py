#!/usr/bin/env python3
"""Symlink completed runs from an old results root into a new one when the new plan has the same run ID.
Only non-memory runs can match (memory configs carry memory_read), and the same ID means the same config,
so these runs would be retrained identically. Reads DST/plan.json; never writes into SRC.
Example: reuse_runs.py results results_prev"""
import sys,json,os
from pathlib import Path

def main():
 if len(sys.argv)!=3:raise SystemExit(__doc__)
 src,dst=Path(sys.argv[1]),Path(sys.argv[2])
 ids=[c['run_id'] for c in json.loads((dst/'plan.json').read_text())['runs']];linked=0
 (dst/'runs').mkdir(parents=True,exist_ok=True)
 for i in ids:
  old,new=src/'runs'/i,dst/'runs'/i
  if new.exists() or new.is_symlink() or not (old/'status.json').exists():continue
  if json.loads((old/'status.json').read_text())['state']!='completed' or not (old/'result.json').exists():continue
  if json.loads((old/'config.json').read_text())['run_id']!=i:raise SystemExit(f'Config mismatch in {old}')
  new.symlink_to(os.path.relpath(old.resolve(),new.parent.resolve()));linked+=1
 print(f'Reused {linked} completed runs from {src} in {dst} ({len(ids)} planned)',flush=True)
if __name__=='__main__':main()
