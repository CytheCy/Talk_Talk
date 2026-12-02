"""Evaluate per-output-channel weight-only INT8/INT4 on a trained encoder stage."""
from pathlib import Path
import json,time
import numpy as np,torch,openvino as ov
from openvino import opset13 as op
from safetensors.torch import load_file
from auk.model.vae.bigvgan_flow_vae import Encoder
p=Path('artifacts/trained-encoder');torch.set_num_threads(4)
e=Encoder(out_channels=64,use_vae=True,down_sample_factors=[2,2,2,3,4,5]).eval();state=load_file('models/AuK-Flash/vae.safetensors');e.load_state_dict({k.removeprefix('audio_encoder.'):v for k,v in state.items() if k.startswith('audio_encoder.')},strict=True);del state
x=torch.from_numpy(np.load(p/'input.npy'))
with torch.inference_mode():
 for layer in list(e.generator)[:18]:x=layer(x)
 ref=e.generator[18](x).numpy()
rows=[];core=ov.Core()
for bits in [8,4]:
 model=core.read_model(p/'stage-18.xml');compressed=0
 for n in model.get_ordered_ops():
  if n.get_type_name()!='Convolution':continue
  w=n.input_value(1).get_node()
  if w.get_type_name()!='Constant':raise RuntimeError('Expected folded trained convolution weights')
  data=np.array(w.data,dtype=np.float32);axis=tuple(range(1,data.ndim));limit=2**(bits-1)-1
  scale=np.maximum(np.max(abs(data),axis=axis,keepdims=True)/limit,1e-12).astype(np.float32);quant=np.clip(np.rint(data/scale),-limit,limit).astype(np.int8)
  if bits==8:q=op.constant(quant)
  else:
   tensor=ov.Tensor(ov.Type.i4,list(quant.shape));flat=quant.reshape(-1).astype(np.uint8)&15;tensor.data[:]=flat[::2]|(flat[1::2]<<4);q=op.constant(tensor)
  restored=op.multiply(op.convert(q,ov.Type.f32),op.constant(scale));n.input(1).replace_source_output(restored.output(0));compressed+=data.nbytes
 model.validate_nodes_and_infer_types();ov.save_model(model,p/f'stage-18-int{bits}.xml',compress_to_fp16=False)
 for device in ['CPU','NPU']:
  start=time.perf_counter();cm=core.compile_model(str(p/f'stage-18-int{bits}.xml'),device);ct=time.perf_counter()-start;start=time.perf_counter();y=cm([x.numpy()])[0].copy();dt=time.perf_counter()-start
  actual=cm.get_property('EXECUTION_DEVICES');actual=[actual] if isinstance(actual,str) else list(actual)
  if any(d.split('.')[0]!=device for d in actual):raise RuntimeError(actual)
  r=dict(weight_only=True,native_integer_compute_verified=False,bits=bits,device=device,execution_devices=actual,original_weight_bytes=compressed,stored_bin_bytes=(p/f'stage-18-int{bits}.bin').stat().st_size,compile_seconds=ct,inference_seconds=dt,relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),max_abs_error=float(np.abs(y-ref).max()))
  rows.append(r);(p/'weight-compression-tests.json').write_text(json.dumps(rows,indent=2)+'\n');print(r,flush=True)
