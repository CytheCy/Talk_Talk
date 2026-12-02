"""Capture and export every complete trained generator transformer block."""
from pathlib import Path
import json,time,gc
import torch,openvino as ov
from omegaconf import OmegaConf
from safetensors.torch import load_file
from auk.model.flux2_edit import Flux2Edit
p=Path('artifacts/generator-blocks');p.mkdir(exist_ok=True);torch.set_num_threads(4)
f=torch.load('artifacts/generator/inputs.pt',weights_only=True)
cfg=OmegaConf.to_container(OmegaConf.load('models/AuK-Flash/config.yaml').model.arch,resolve=True);cfg['attn_backend']='torch';cfg['checkpoint_activations']=False
with torch.device('meta'):m=Flux2Edit(**cfg,latent_dim=64)
s=load_file('models/AuK-Flash/auk_flash.safetensors');m.load_state_dict({k.removeprefix('transformer.'):v for k,v in s.items() if k.startswith('transformer.')},strict=True,assign=True);del s;m.eval()
fixtures={};hooks=[];blocks=list(m.transformer_blocks)+list(m.single_transformer_blocks)
for i,b in enumerate(blocks):
 def capture(module,args,kwargs,index=i):
  fixtures[index]=(tuple(v.detach().clone() if isinstance(v,torch.Tensor) else v for v in args),{k:v.detach().clone() if isinstance(v,torch.Tensor) else v for k,v in kwargs.items()})
 hooks.append(b.register_forward_pre_hook(capture,with_kwargs=True))
with torch.inference_mode():m(**f,cache=False)
for h in hooks:h.remove()
manifest=[]
from torch.utils._pytree import tree_flatten,tree_unflatten
class Wrapper(torch.nn.Module):
 def __init__(self,block,flat,spec):super().__init__();self.block=block;self.flat=flat;self.spec=spec
 def forward(self,*values):
  it=iter(values);flat=[next(it) if isinstance(v,torch.Tensor) else v for v in self.flat];args,kwargs=tree_unflatten(flat,self.spec);return self.block(*args,**kwargs)
for i,b in enumerate(blocks):
 args,kwargs=fixtures[i];flat,spec=tree_flatten((args,kwargs));values=tuple(v for v in flat if isinstance(v,torch.Tensor))
 wrapper=Wrapper(b,flat,spec)
 shapes=[]
 for v in values:
  shape=list(v.shape)
  if len(shape)==3 and shape[1] in [168,668]:shape[1]=-1
  if len(shape)==2:
   if shape[0] in [168,668]:shape[0]=-1
   elif shape[1] in [168,668]:shape[1]=-1
  shapes.append(shape)
 start=time.perf_counter();ir=ov.convert_model(wrapper,example_input=values,input=shapes)
 for j,port in enumerate(ir.inputs):port.get_tensor().set_names({f'input_{j}'})
 ov.save_model(ir,p/f'block-{i}.xml',compress_to_fp16=False)
 torch.save(values,p/f'block-{i}-inputs.pt')
 row=dict(index=i,shapes=[list(v.shape) for v in values],dynamic_shapes=shapes,seconds=time.perf_counter()-start)
 manifest.append(row);(p/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(i,row['seconds'],flush=True)
 del ir,wrapper;gc.collect()
