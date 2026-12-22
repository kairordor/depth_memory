#!/usr/bin/env python3
"""Synthetic CPU checks; no CIFAR training/download."""
import tempfile,json
from pathlib import Path
from types import SimpleNamespace
import depth_memory_experiment as e
import evaluate_efficiency as f

def main():
 e.load_dependencies();e.torch.set_num_threads(1);e.seed_all(12)
 class Fake:
  def __len__(self):return 8
  def __getitem__(self,i):
   g=e.torch.Generator().manual_seed(i)
   return e.torch.randn(3,32,32,generator=g),i%10,i
 with tempfile.TemporaryDirectory() as td:
  root=Path(td);study=root/'study';study.mkdir()
  e.atomic_json(study/'study.json',e.scientific_config(e.args_parser().parse_args([])))
  plan=f.full_plan(study);assert len(plan)==650 and sum(f.selected(c) for c in plan)==120
  assert len(f.ready(study,plan))==650
  a=SimpleNamespace(study=study,output=root/'efficiency',inference_batches=[1,4],warmup=1,repeats=3,split='test',samples=8,workers=0)
  for method in ['resnet','two_skip','memory_fixed','memory_learned']:
   c=dict(method=method,eta=.5,beta=.1 if method=='memory_learned' else .5,width=4,blocks_per_stage=2,dataset='cifar10',seed=0,batch_size=16,run_id=method)
   model=e.build_model(c).eval();x=e.torch.randn(2,3,32,32);expected=model(x);baseline=f.macs(model,x)
   assert f.skip_blocks(model,method,0)==[] and e.torch.equal(expected,model(x))
   checkpoint_dir=study/'runs'/method;checkpoint_dir.mkdir(parents=True);e.save_torch(checkpoint_dir/'best.pt',dict(config=c,epoch=1,model=model.state_dict()))
   skipped=f.skip_blocks(model,method,.5);assert skipped==[3,5]
   def forbidden(*args):raise AssertionError('Skipped convolution executed')
   for i in skipped:model.blocks[i].conv1.forward=forbidden;model.blocks[i].conv2.forward=forbidden
   assert e.torch.isfinite(model(x)).all()
   assert f.macs(model,x)<baseline
   f.evaluate_one(c,a,e.torch.device('cpu'),Fake())
   result=json.loads((a.output/'runs'/method/'result.json').read_text());assert len(result['conditions'])==10
   values=[r['conv_linear_macs'] for r in result['conditions'] if r['inference_batch']==1];assert values[0]>values[1]>values[2] and values[0]>values[3]>values[4]
   before=(a.output/'runs'/method/'result.json').stat().st_mtime_ns
   f.evaluate_one(c,a,e.torch.device('cpu'),Fake())
   assert before==(a.output/'runs'/method/'result.json').stat().st_mtime_ns
  for pattern,fraction,expected in [('late',.25,[12,13,14]),('late',.5,[8,9,11,12,13,14]),('distributed',.25,[4,9,14]),('distributed',.5,[2,4,7,9,12,14])]:
   m=e.build_model(dict(c,blocks_per_stage=5)).eval()
   ids=f.skip_blocks(m,c['method'],fraction,pattern);assert ids==expected,(pattern,ids)
   for i in ids:m.blocks[i].conv1.forward=forbidden;m.blocks[i].conv2.forward=forbidden
   assert e.torch.isfinite(m(e.torch.randn(2,3,32,32))).all()
  rows=f.summarize(a.output);assert len(rows)==40
  assert (a.output/'paired_distributed_vs_late.csv').exists() and (a.output/'paired_vs_resnet.csv').exists() and list(a.output.glob('*.png'))
 print('EFFICIENCY TEST PASS: unchanged zero-skip output; skipped convolutions never execute; MACs decrease; stage transitions preserved; four models; measurements, predictions, tables, plots, resume and 650-run gate')
if __name__=='__main__':main()
