"""Compare a second text length against trained PyTorch with exact tensors."""
import json,time
from pathlib import Path
import torch,numpy as np,openvino as ov
from omegaconf import OmegaConf
from safetensors.torch import load_file
from auk.model.flux2_edit import Flux2Edit
p=Path('artifacts/generator');torch.set_num_threads(4);f=torch.load(p/'inputs.pt',weights_only=True);f['text']=f['text'][:,:100].contiguous();f['c_mask']=f['c_mask'][:,:100].contiguous()
cfg=OmegaConf.to_container(OmegaConf.load('models/AuK-Flash/config.yaml').model.arch,resolve=True);cfg['attn_backend']='torch'
with torch.device('meta'):m=Flux2Edit(**cfg,latent_dim=64)
s=load_file('models/AuK-Flash/auk_flash.safetensors');m.load_state_dict({k.removeprefix('transformer.'):v for k,v in s.items() if k.startswith('transformer.')},strict=True,assign=True);del s;m.eval()
with torch.inference_mode():ref=m(**f,cache=False).numpy()
del m
core=ov.Core();ir=core.read_model(p/'dynamic-conv2d.xml');ir.reshape({k:list(v.shape) for k,v in f.items()});cm=core.compile_model(ir,'GPU',{'INFERENCE_PRECISION_HINT':'f32','EXECUTION_MODE_HINT':'ACCURACY'})
y=cm({k:v.numpy() for k,v in f.items()})[0].copy();rel=float(np.linalg.norm(y-ref)/np.linalg.norm(ref));r=dict(text_length=100,relative_l2=rel,max_abs_error=float(np.abs(y-ref).max()),passed=rel<.02)
(p/'text-length-100.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
