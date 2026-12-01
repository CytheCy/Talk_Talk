"""Diagnose precision error per trained encoder stage using reference inputs."""
import json,time
from pathlib import Path
import numpy as np
import torch,openvino as ov
from safetensors.torch import load_file
from auk.model.vae.bigvgan_flow_vae import Encoder

torch.set_num_threads(4)
p=Path('artifacts/trained-encoder')
m=Encoder(out_channels=64,use_vae=True,down_sample_factors=[2,2,2,3,4,5]).eval()
s=load_file('models/AuK-Flash/vae.safetensors');m.load_state_dict({k.removeprefix('audio_encoder.'):v for k,v in s.items() if k.startswith('audio_encoder.')});del s
for mod in m.modules():
 try:torch.nn.utils.remove_weight_norm(mod)
 except ValueError:pass
core=ov.Core();x=torch.from_numpy(np.load(p/'input.npy'));records=[];hybrid=x.numpy()
for index,layer in enumerate(m.generator):
 with torch.inference_mode():ref=layer(x.clone()).numpy()
 ir=ov.convert_model(layer,example_input=x.clone(),input=[list(x.shape)])
 if isinstance(layer,torch.nn.LeakyReLU):
  hybrid=np.where(hybrid>0,hybrid,hybrid*.2);x=torch.from_numpy(ref);continue
 t=time.perf_counter();cm=core.compile_model(ir,'NPU');compile_seconds=time.perf_counter()-t
 t=time.perf_counter();out=cm([x.numpy()])[0].copy();infer_seconds=time.perf_counter()-t
 rel=float(np.linalg.norm(out-ref)/np.linalg.norm(ref))
 # Conservative local error gate, explicitly select GPU FP32 for sensitive stages.
 device='NPU' if rel < .001 else 'GPU'
 if device=='GPU':cm=core.compile_model(ir,'GPU',{'INFERENCE_PRECISION_HINT':'f32'})
 hybrid=cm([hybrid])[0].copy()
 ov.save_model(ir,p/f'stage-{index}.xml',compress_to_fp16=False)
 records.append(dict(stage=index,device=device,npu_local_relative_l2=rel,npu_compile_seconds=compile_seconds,npu_infer_seconds=infer_seconds,shape=list(ref.shape),hybrid_relative_l2=float(np.linalg.norm(hybrid-ref)/np.linalg.norm(ref))))
 (p/'partition.json').write_text(json.dumps(records,indent=2)+'\n');print(records[-1],flush=True)
 x=torch.from_numpy(ref)
np.save(p/'hybrid-output.npy',hybrid)
