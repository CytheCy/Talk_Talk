"""Test one original trained AuK SwiGLU FFN on NPU, using captured real inputs.

This bounded component experiment loads about 54 MiB of weights. It does not
claim complete generator or audio quality equivalence from an isolated test.
"""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch,openvino as ov
from safetensors import safe_open
from auk.model.modules import SwiGLUFeedForward
torch.set_num_threads(6);folder=ROOT/'artifacts/npu-ffn';folder.mkdir(exist_ok=True)
x=torch.from_numpy(np.fromfile(folder/'input/first_ff_input.f32',dtype='<f4').reshape(1,-1,1536))
with torch.device('meta'):model=SwiGLUFeedForward(dim=1536,mult=2)
with safe_open(ROOT/'models/AuK-Flash/auk_flash.safetensors',framework='pt') as weights:
 model.load_state_dict({name:weights.get_tensor('transformer.transformer_blocks.0.ff_x.'+name) for name in ['linear_in.weight','linear_out.weight']},strict=True,assign=True)
model.eval();core=ov.Core()
with torch.inference_mode():
 begin=time.perf_counter();reference=model(x).numpy();cpu_seconds=time.perf_counter()-begin
 def converted(module,example,name):
  graph=ov.convert_model(module,example_input=example);graph.reshape({0:list(example.shape)});ov.save_model(graph,folder/(name+'.xml'),compress_to_fp16=True)
  begin=time.perf_counter();compiled=core.compile_model(graph,'NPU');compile_seconds=time.perf_counter()-begin
  actual=compiled.get_property('EXECUTION_DEVICES');actual=[actual] if isinstance(actual,str) else list(actual)
  if not actual or any(d.split('.')[0]!='NPU' for d in actual):raise RuntimeError('Unexpected execution device '+str(actual))
  return compiled,compile_seconds,actual
 rows=[]
 for partition in [False,True]:
  try:
   if partition:
    a,compile_a,actual=converted(model.linear_in,x,'linear-in');z=model.linear_in(x);h=model.act_fn(z);b,compile_b,_=converted(model.linear_out,h,'linear-out');compile_seconds=compile_a+compile_b
    def run():
     z=torch.from_numpy(a([x.numpy()])[0].copy());return b([model.act_fn(z).numpy()])[0].copy()
   else:
    compiled,compile_seconds,actual=converted(model,x,'ffn')
    def run():return compiled([x.numpy()])[0].copy()
   times=[]
   for _ in range(5):
    begin=time.perf_counter();output=run();times.append(time.perf_counter()-begin)
   finite=bool(np.isfinite(output).all());error=float(np.linalg.norm(output-reference)/np.linalg.norm(reference)) if finite else None
   rows.append(dict(partition='NPU linears, CPU FP32 SwiGLU' if partition else 'complete FFN NPU',actual_devices=actual,compile_seconds=compile_seconds,inference_seconds=times,finite=finite,relative_l2=error,max_abs_error=float(abs(output-reference).max()) if finite else None,passed=finite and error<.02))
  except Exception as e:rows.append(dict(partition='split' if partition else 'complete',passed=False,error=str(e)))
  (folder/'result.json').write_text(json.dumps(dict(trained_component='transformer.transformer_blocks.0.ff_x',input_shape=list(x.shape),weight_elements=sum(p.numel() for p in model.parameters()),original_cpu_seconds=cpu_seconds,concurrent_system_work=True,audio_equivalence_not_established=True,results=rows),indent=2)+'\n');print(rows[-1],flush=True)
