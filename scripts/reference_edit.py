#!/usr/bin/env python3
"""Pinned upstream Flash reference, portable torch attention, no cloud services."""
import argparse
from pathlib import Path
import json
import time
import torch
from auk.infer.infer_auk import AukInfer, save_audio

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',required=True)
p.add_argument('--output',required=True)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--instruction',default="Remove background noise and preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery.")
a=p.parse_args();root=Path(__file__).resolve().parents[1]
torch.set_num_threads(6)
start=time.perf_counter()
engine=AukInfer(config_path=str(root/'models/AuK-Flash/config.yaml'),ckpt_path=str(root/'models/AuK-Flash/auk_flash.safetensors'),qwen_path=str(root/'models/Qwen2.5-Omni-3B'),device='cpu',dtype='fp32')
loaded=time.perf_counter()
torch.manual_seed(a.seed)
audio,sr=engine.generate([{'role':'user','content':[{'type':'text','text':a.instruction},{'type':'audio','audio':a.input}]}],audio=a.input,gen_seconds=5,seed=a.seed)
save_audio(audio,sr,a.output)
Path(a.output+'.json').write_text(json.dumps(dict(seed=a.seed,instruction=a.instruction,devices={'qwen':'CPU','generator':'CPU','vae':'CPU'},load_seconds=loaded-start,inference_seconds=time.perf_counter()-loaded,sample_rate=sr,samples=audio.shape[-1]),indent=2)+'\n')
