from pathlib import Path
import torch,json,time,numpy as np
from omegaconf import OmegaConf
from safetensors.torch import load_file
from auk.model.flux2_edit import Flux2Edit
p=Path('artifacts/generator');torch.set_num_threads(4)
f=torch.load(p/'inputs.pt',weights_only=True);ref=torch.load(str(p/'inputs.pt')+'.output.pt',weights_only=True).numpy()
cfg=OmegaConf.to_container(OmegaConf.load('models/AuK-Flash/config.yaml').model.arch,resolve=True);cfg['attn_backend']='torch'
with torch.device('meta'):m=Flux2Edit(**cfg,latent_dim=64)
s=load_file('models/AuK-Flash/auk_flash.safetensors');m.load_state_dict({k.removeprefix('transformer.'):v for k,v in s.items() if k.startswith('transformer.')},strict=True,assign=True);del s;m.eval()
with torch.inference_mode():
 start=time.perf_counter();out=m(**f,cache=False).numpy();dt=time.perf_counter()-start
r=dict(seconds=dt,relative_l2=float(np.linalg.norm(out-ref)/np.linalg.norm(ref)),max_abs_error=float(np.abs(out-ref).max()))
(p/'torch-fixture-check.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
