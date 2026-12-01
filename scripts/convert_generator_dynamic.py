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
start=time.perf_counter();ir=ov.convert_model(w,example_input=inputs,input=[(n,([1,-1,2048] if n=='text' else [1,-1] if n=='c_mask' else list(v.shape))) for n,v in zip(names,inputs)]);ov.save_model(ir,p/'dynamic-step.xml',compress_to_fp16=False)
(p/'dynamic-conversion.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')
print('Conversion complete',flush=True)
