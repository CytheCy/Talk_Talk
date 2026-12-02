"""Compare actual Vulkan flow output decoded by GPU GGUF and original PyTorch VAE."""
from pathlib import Path
import json,time
import torch,numpy as np,soundfile as sf
from omegaconf import OmegaConf
from auk.model.vae import load_vae_model,BigVGANFlowVAEConfig
p=Path('artifacts/decoder');torch.set_num_threads(6)
config=OmegaConf.load('models/AuK-Flash/config.yaml');cfg=BigVGANFlowVAEConfig.from_dict(OmegaConf.to_container(config.model.vae.model_init_kwargs,resolve=True));model=load_vae_model('BigVGANFlowVAE',cfg,'models/AuK-Flash/vae.safetensors',map_location='cpu').eval()
x=torch.from_numpy(np.fromfile(p/'latents.f32',dtype='<f4').reshape(1,-1,64))
with torch.inference_mode():
 start=time.perf_counter();y=model.inference_from_latents(model.denormalize(x).transpose(1,2)).squeeze().numpy();seconds=time.perf_counter()-start
sf.write(p/'torch.wav',y,24000,subtype='FLOAT');gpu,sr=sf.read(p/'capture.wav',dtype='float32');r=dict(seconds=seconds,shape=list(y.shape),relative_l2=float(np.linalg.norm(y-gpu)/np.linalg.norm(y)),max_abs_error=float(abs(y-gpu).max()))
(p/'comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
