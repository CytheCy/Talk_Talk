"""Export a complete trained fixed-shape Flash step from captured reference tensors."""
from pathlib import Path
import time,json,resource
import torch,openvino as ov,numpy as np
from omegaconf import OmegaConf
from safetensors.torch import load_file
from auk.model.flux2_edit import Flux2Edit

torch.set_num_threads(4);p=Path('artifacts/generator');p.mkdir(exist_ok=True)
f=torch.load(p/'inputs.pt',weights_only=True)
cfg=OmegaConf.to_container(OmegaConf.load('models/AuK-Flash/config.yaml').model.arch,resolve=True);cfg['attn_backend']='torch'
with torch.device('meta'):m=Flux2Edit(**cfg,latent_dim=64)
s=load_file('models/AuK-Flash/auk_flash.safetensors');m.load_state_dict({k.removeprefix('transformer.'):v for k,v in s.items() if k.startswith('transformer.')},strict=True,assign=True);del s
m.eval()
class Step(torch.nn.Module):
 def __init__(self,model):super().__init__();self.model=model
 def forward(self,x,text,time,c_mask,ref,ref_mask):return self.model(x=x,text=text,time=time,c_mask=c_mask,ref=ref,ref_mask=ref_mask,cache=False)
w=Step(m);names=['x','text','time','c_mask','ref','ref_mask'];inputs=tuple(f[n] for n in names)
start=time.perf_counter();ir=ov.convert_model(w,example_input=inputs,input=[(n,list(v.shape)) for n,v in zip(names,inputs)]);ov.save_model(ir,p/'step.xml',compress_to_fp16=False)
(p/'conversion.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')
print('Conversion complete',flush=True)
del w,m
core=ov.Core();start=time.perf_counter();cm=core.compile_model(ir,'GPU',{'INFERENCE_PRECISION_HINT':'f32'});compile_seconds=time.perf_counter()-start
actual=cm.get_property('EXECUTION_DEVICES');print(actual,flush=True)
start=time.perf_counter();y=cm([v.numpy() for v in inputs])[0].copy();seconds=time.perf_counter()-start
ref=torch.load(str(p/'inputs.pt')+'.output.pt',weights_only=True).numpy()
np.save(p/'gpu-output.npy',y)
r=dict(execution_devices=list(actual),compile_seconds=compile_seconds,inference_seconds=seconds,relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),max_abs_error=float(np.abs(y-ref).max()),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
(p/'GPU.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
