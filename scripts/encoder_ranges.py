import torch,numpy as np,json
from pathlib import Path
from safetensors.torch import load_file
from auk.model.vae.bigvgan_flow_vae import Encoder
p=Path('artifacts/trained-encoder');torch.set_num_threads(4)
m=Encoder(out_channels=64,use_vae=True,down_sample_factors=[2,2,2,3,4,5]).eval()
s=load_file('models/AuK-Flash/vae.safetensors');m.load_state_dict({k.removeprefix('audio_encoder.'):v for k,v in s.items() if k.startswith('audio_encoder.')});del s
ranges=[]
for name,mod in m.named_modules():
 if isinstance(mod,torch.nn.Conv1d):mod.register_forward_hook(lambda module,i,o,n=name:ranges.append(dict(name=n,min=float(o.min()),max=float(o.max()),rms=float(o.square().mean().sqrt()))))
with torch.inference_mode():m(torch.from_numpy(np.load(p/'input.npy')))
Path('artifacts/encoder-activation-ranges.json').write_text(json.dumps(ranges,indent=2)+'\n')
print(sorted(ranges,key=lambda v:max(abs(v['min']),abs(v['max'])),reverse=True)[:5])
