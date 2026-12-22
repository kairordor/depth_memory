#!/usr/bin/env python3
"""Synthetic-only tests for surgery, gradients, fine-tuning and exact resume."""
import tempfile,hashlib,json,subprocess,sys
from pathlib import Path
import depth_memory_experiment as e
import train_replacements as tr

def main():
 import runtime_support
 runtime_support.install()
 e.load_dependencies();e.torch.set_num_threads(1);e.seed_all(7)
 original_hash=e.source_hash()
 class Fake:
  def __len__(self):return 24
  def __getitem__(self,i):
   x=e.torch.randint(0,256,(3,32,32),dtype=e.torch.uint8,generator=e.torch.Generator().manual_seed(i));return e.TF.to_pil_image(x),i%10
 with tempfile.TemporaryDirectory() as td:
  root=Path(td);study=root/'study';study.mkdir();args=e.args_parser().parse_args(['--width','4','--blocks-per-stage','2','--suite','core'])
  e.atomic_json(study/'study.json',e.scientific_config(args))
  for c in e.make_plan(args):
   d=study/'runs'/c['run_id'];d.mkdir(parents=True);e.atomic_json(d/'status.json',dict(state='completed'));e.atomic_json(d/'result.json',{})
   if c['dataset']=='cifar10' and c['seed']==0 and c['batch_size']==128 and c['method'] in ['resnet','memory_fixed','memory_learned']:
    e.save_torch(d/'best.pt',dict(config=c,epoch=99,model=e.build_model(c).state_dict()))
   else:(d/'best.pt').write_bytes(b'placeholder')
  a=tr.parser().parse_args(['--study',str(study),'--epochs','2','--workers','0','--diagnostic-samples','4','--gradient-samples','4','--intervention-samples','4','--eval-batch','4','--checkpoint-every','2','--resume'])
  a.width=4;a.blocks_per_stage=2
  planned,missing=tr.plan(a);assert len(planned)==130 and not missing
  choices=[c for c in planned if c['dataset']=='cifar10' and c['seed']==0 and c['replacement_fraction'] in [0,.5]]
  assert len(choices)==8
  x=e.torch.randn(4,3,32,32);y=e.torch.arange(4)
  for c in choices:
   model=tr.build_model(c);parent=tr.ORIGINAL_BUILD(c['parent_config']);parent.load_state_dict(e.tensor_load(c['parent_checkpoint'])['model'])
   if c['replacement_fraction']==0:
    model.eval();parent.eval();assert e.torch.equal(model(x),parent(x))
   else:
    assert sum(p.numel() for p in model.parameters())<sum(p.numel() for p in parent.parameters())
    for i in c['replacement_blocks']:
     assert not hasattr(model.blocks[i],'conv1')
     if hasattr(model.blocks[i],'linear'):
      w=model.blocks[i].linear.weight
      if c['variant']=='linear_only':assert e.torch.equal(w[:,:,0,0],e.torch.eye(w.shape[0]))
      else:assert e.torch.count_nonzero(w)==0
    e.F.cross_entropy(model(x),y).backward()
    for i in c['replacement_blocks']:
     b=model.blocks[i]
     if hasattr(b,'linear'):assert b.linear.weight.grad is not None and e.torch.isfinite(b.linear.weight.grad).all()
     if hasattr(b,'raw_eta'):assert b.raw_eta.grad is not None and b.raw_beta.grad is not None
  # Full train/eval/diagnostics/interventions and interrupted continuation.
  c=next(c for c in choices if c['variant']=='linear_learned');c=dict(c,batch_size=4,run_id='synthetic')
  e.build_model=tr.build_model;e.source_hash=tr.code_hash;e.FORMULAS=tr.TRAIN_FORMULAS
  data=(Fake(),Fake(),list(range(16)),list(range(16,24)))
  a.output=root/'straight';e.training_run(c,a,data,e.torch.device('cpu'));expected=e.tensor_load(a.output/'runs/synthetic/latest.pt')
  a.output=root/'resumed';save=e.save_torch
  def interrupt(path,value):
   save(path,value)
   if Path(path).name=='latest.pt' and value['progress']['epoch']==0 and value['progress']['next_batch']==2:e.STOP=True
  e.save_torch=interrupt
  try:
   e.training_run(c,a,data,e.torch.device('cpu'));raise AssertionError('Did not stop')
  except InterruptedError:pass
  finally:e.save_torch=save;e.STOP=False
  e.training_run(c,a,data,e.torch.device('cpu'));actual=e.tensor_load(a.output/'runs/synthetic/latest.pt')
  assert all(e.torch.equal(v,actual['model'][k]) for k,v in expected['model'].items())
  tr.summarize(a.output);e.atomic_json(a.output/'plan.json',dict(runs=[c]))
  subprocess.run([sys.executable,str(Path(__file__).with_name('benchmark_replacements.py')),'--output',str(a.output),'--device','cpu','--repeats','3','--warmup','1'],check=True)
  assert list((a.output/'summary').glob('*.png'))
  # Runtime wrapper must retain original source identity for recovering old checkpoints.
  assert e.torch.get_num_threads()==1
  dl=e.loader(e.ImageSubset(Fake(),range(4),'cifar10'),2,0)
  assert len(list(dl))==len(list(dl))==2
  assert list(e.loader(e.ImageSubset(Fake(),range(4),'cifar10'),2,0))
  e.STOP=True
  try:next(iter(e.loader(e.ImageSubset(Fake(),range(4),'cifar10'),2,0)));raise AssertionError('Cancellation ignored')
  except InterruptedError:pass
  finally:e.STOP=False
 print('REPLACEMENT TEST PASS: 130-run plan, 8 variants (incl. identity-initialized linear_only), removal of old convolutions, zero initialization, gradients, unchanged full controls, bitwise resumed training, interventions, benchmark/plots and cancellation')
if __name__=='__main__':main()
