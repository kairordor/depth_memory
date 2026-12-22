#!/usr/bin/env python3
"""Synthetic CPU tests only. No CIFAR download or GPU training."""
import tempfile, subprocess, sys
from pathlib import Path
import depth_memory_experiment as e

def main():
 e.load_dependencies(); e.self_test(); e.torch.set_num_threads(1)
 class Synthetic:
  def __init__(self,n):
   g=e.torch.Generator().manual_seed(123)
   self.images=e.torch.randint(0,256,(n,3,32,32),dtype=e.torch.uint8,generator=g)
  def __len__(self):return len(self.images)
  def __getitem__(self,i):return e.TF.to_pil_image(self.images[i]),i%10
 with tempfile.TemporaryDirectory() as td:
  a=e.args_parser().parse_args(['--epochs','2','--width','4','--blocks-per-stage','2','--workers','0','--eval-batch','4','--diagnostic-samples','4','--gradient-samples','4','--intervention-samples','4','--checkpoint-every','2','--resume'])
  c=dict(e.scientific_config(a),dataset='cifar10',method='memory_learned',batch_size=4,eta=.5,beta=.1,seed=4,run_id='synthetic')
  data=(Synthetic(24),Synthetic(8),list(range(16)),list(range(16,24)))
  a.output=Path(td)/'uninterrupted';e.training_run(c,a,data,e.torch.device('cpu'))
  expected=e.tensor_load(a.output/'runs/synthetic/latest.pt')
  a.output=Path(td)/'resumed'; original=e.save_torch
  def stop_after_checkpoint(path,value):
   original(path,value)
   if Path(path).name=='latest.pt' and value['progress']['epoch']==0 and value['progress']['next_batch']==2:e.STOP=True
  e.save_torch=stop_after_checkpoint
  try:
   e.training_run(c,a,data,e.torch.device('cpu'))
   raise AssertionError('Interruption was not triggered')
  except InterruptedError:pass
  finally:e.save_torch=original;e.STOP=False
  e.training_run(c,a,data,e.torch.device('cpu'))
  actual=e.tensor_load(a.output/'runs/synthetic/latest.pt')
  assert all(e.torch.equal(v,actual['model'][k]) for k,v in expected['model'].items()),'Full training resume mismatch'
  for ra,rb in zip(expected['progress']['history'],actual['progress']['history']):
   for key in ['train_loss','train_accuracy','validation_loss','validation_accuracy','best_epoch']:assert ra[key]==rb[key],key
  e.summary(a.output)
  assert (a.output/'runs/synthetic/selected/interventions/effects.csv').exists()
  subprocess.run([sys.executable,str(Path(__file__).with_name('plot_results.py')),'--output',str(a.output)],check=True)
  assert (a.output/'plots/synthetic/coefficients.png').exists()
  for method in ['plain','resnet','two_skip','memory_fixed']:
   model=e.build_model(dict(c,method=method,beta=-.9 if method=='memory_fixed' else .5))
   z=model(e.torch.randn(4,3,32,32));e.F.cross_entropy(z,e.torch.arange(4)).backward()
   assert e.torch.isfinite(z).all()
 print('INTEGRATION PASS: mid-epoch resume is bitwise equal, final evaluation, diagnostics, interventions, summaries, all five methods')

if __name__=='__main__':main()
