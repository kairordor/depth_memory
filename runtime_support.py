"""Runtime-only recovery instrumentation; preserves original training source/hash."""
import faulthandler,time,os
import depth_memory_experiment as e

def install():
 os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
 original_dependencies=e.load_dependencies
 def dependencies():
  original_dependencies();e.torch.set_num_threads(1)
 e.load_dependencies=dependencies
 original_loader=e.loader
 def loader(ds,batch,workers,indices=None):
  if workers!=0:raise ValueError('Recovery/replacement runners require --workers 0')
  faulthandler.cancel_dump_traceback_later();faulthandler.dump_traceback_later(600,repeat=True)
  base=original_loader(ds,batch,0,indices)
  # Generator checks cancellation between batches, including final evaluation.
  def batches():
   tick=time.monotonic()
   for i,value in enumerate(base):
    if e.STOP:raise InterruptedError('Stop requested at data batch boundary; resume from latest checkpoint')
    if time.monotonic()-tick>60:
     print('DATA progress batch',i+1,flush=True);tick=time.monotonic();faulthandler.cancel_dump_traceback_later();faulthandler.dump_traceback_later(600,repeat=True)
    yield value
  class Reiterable:
   def __iter__(self):return batches()
   def __len__(self):return len(base)
  return Reiterable()
 e.loader=loader
 original_evaluate=e.evaluate
 def evaluate(*args,**kwargs):
  print('EVALUATE start',flush=True);tick=time.monotonic()
  result=original_evaluate(*args,**kwargs)
  print('EVALUATE done',round(time.monotonic()-tick,2),'seconds',flush=True);return result
 e.evaluate=evaluate
 original_runtime=e.runtime
 def runtime(device):
  return dict(original_runtime(device),runtime_overrides=dict(data_workers=0,torch_cpu_threads=e.torch.get_num_threads(),reason='avoid multiprocessing/thread interaction; root cause of previous stall unconfirmed'))
 e.runtime=runtime
 faulthandler.enable();faulthandler.dump_traceback_later(600,repeat=True)
