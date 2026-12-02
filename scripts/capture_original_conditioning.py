"""Capture full, original trained CPU Qwen/fusion outputs for backend isolation."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from safetensors import safe_open
from transformers import Qwen2_5OmniProcessor,Qwen2_5OmniThinkerForConditionalGeneration
from auk.model.cfm_edit import CFMEdit
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--requests',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
args.output_dir.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
thinker=Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(ROOT/'models/Qwen2.5-Omni-3B',torch_dtype=torch.bfloat16,local_files_only=True).eval()
if thinker.visual is not None:del thinker.visual;thinker.visual=None
processor=Qwen2_5OmniProcessor.from_pretrained(ROOT/'models/Qwen2.5-Omni-3B',local_files_only=True)
stub=torch.nn.Identity();stub.dim=1536
model=CFMEdit(stub,thinker,processor,num_channels=64).eval()
with safe_open(ROOT/'models/AuK-Flash/auk_flash.safetensors',framework='pt') as weights:
 with torch.no_grad():
  for key in ['layer_weights','layer_scale']:getattr(model,key).copy_(weights.get_tensor(key))
requests=json.loads(args.requests.read_text());reports=[]
for request in requests:
 messages=[{'role':'user','content':[{'type':'text','text':request['text']},{'type':'audio','audio':request['audio']}]}]
 start=time.perf_counter()
 with torch.inference_mode():
  inputs=model.build_cond_inputs([messages],processor);hidden,mask=model.encode_text(inputs,'cpu')
 if not mask.all():raise RuntimeError('External conditioning currently requires all valid tokens')
 values=hidden.float().contiguous().numpy().astype('<f4')
 if not np.isfinite(values).all() or values.ndim!=3 or values.shape[0]!=1 or values.shape[2]!=2048:raise RuntimeError('Invalid trained conditioning shape')
 destination=(args.output_dir/f"{request['id']}-conditioning.f32").resolve();values.tofile(destination)
 np.save(args.output_dir/f"{request['id']}-token-ids.npy",inputs['input_ids'].numpy())
 request['options']['conditioning_f32']=str(destination)
 reports.append(dict(id=request['id'],shape=list(values.shape),seconds=time.perf_counter()-start,device='CPU',qwen_dtype='bfloat16',fusion_dtype=str(hidden.dtype)))
 print(json.dumps(reports[-1]),flush=True)
(args.output_dir/'requests.json').write_text(json.dumps(requests,indent=2)+'\n')
(args.output_dir/'capture.json').write_text(json.dumps(reports,indent=2)+'\n')
