"""Capture trained PyTorch generator stages on explicit cross-backend inputs."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from auk.model.flux2_edit import Flux2Edit
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--single-step',action='store_true');p.add_argument('--request',type=Path,default=ROOT/'artifacts/original-conditioning/requests.json');p.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/flow-parity/torch');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
request=json.loads(a.request.read_text())[0];options=request['options'];torch.set_num_threads(6)
def tensor(path,width):return torch.from_numpy(np.fromfile(path,dtype='<f4').reshape(1,-1,width))
text=tensor(options['conditioning_f32'],2048);ref=tensor(options['reference_latents_f32'],64);noise=tensor(options['target_noise_f32'],64)
cfg=OmegaConf.to_container(OmegaConf.load(ROOT/'models/AuK-Flash/config.yaml').model.arch,resolve=True);cfg['attn_backend']='torch'
with torch.device('meta'):model=Flux2Edit(**cfg,latent_dim=64)
state=load_file(ROOT/'models/AuK-Flash/auk_flash.safetensors');model.load_state_dict({k.removeprefix('transformer.'):v for k,v in state.items() if k.startswith('transformer.')},strict=True,assign=True);del state;model.eval()
def save(name,value):
 value.detach().float().contiguous().numpy().astype('<f4').tofile(a.output_dir/(name+'.f32'))
def hook(name):return lambda m,i,o:save(name,o)
model.transformer_blocks[0].ff_x.linear_in.register_forward_pre_hook(lambda m,i:save('first_ff_input',i[0]))
model.time_embed.register_forward_hook(hook('time'));model.txt_norm.register_forward_hook(hook('text'))
model.audio_embed.register_forward_hook(lambda m,i,o:save('audio',o[0]))
for index,label in [(0,'first'),(9,'double')]:
 model.transformer_blocks[index].register_forward_hook(lambda m,i,o,label=label:(save(label+'_text',o[0]),save(label+'_audio',o[1])) and None)
model.single_transformer_blocks[-1].register_forward_hook(hook('single'))
with torch.inference_mode():
 start=time.perf_counter();out=model(x=noise,text=text,time=torch.tensor(0.),ref=ref,ref_mask=torch.ones(ref.shape[:2],dtype=torch.bool),c_mask=torch.ones(text.shape[:2],dtype=torch.bool),cache=False);seconds=time.perf_counter()-start
save('velocity',out);(a.output_dir/'reference.json').write_text(json.dumps(dict(seconds=seconds,shapes=dict(text=list(text.shape),reference=list(ref.shape),noise=list(noise.shape)),device='CPU',precision='float32'),indent=2)+'\n');print('Captured trained generator stages',seconds,flush=True)

if a.single_step:sys.exit(0)
for module in model.modules():module._forward_hooks.clear()
for module in model.modules():module._forward_pre_hooks.clear()
with torch.inference_mode():
 times=[0.,0.07612049579620361,0.2928932309150696,0.6173166036605835,1.]
 current=noise.clone()
 for step in range(4):
  save('schedule-time-'+str(step),model.time_embed(torch.tensor([times[step]])))
  velocity=model(x=current,text=text,time=torch.tensor(times[step]),ref=ref,ref_mask=torch.ones(ref.shape[:2],dtype=torch.bool),c_mask=torch.ones(text.shape[:2],dtype=torch.bool),cache=False)
  save('step-'+str(step),velocity);current=current+(times[step+1]-times[step])*velocity
 save('sample',current)
 print('Captured four-step original trajectory',flush=True)
