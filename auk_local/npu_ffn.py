"""Experimental trained FFN placement: NPU FFNs with original CPU orchestration."""
import hashlib
import json
import logging
from pathlib import Path
import time
import numpy as np
import torch
import openvino as ov
from omegaconf import OmegaConf
from safetensors.torch import load_file
from auk.model.flux2_edit import Flux2Edit
from auk.model.modules import SwiGLUFeedForward
from .cache import prune_cache
ROOT=Path(__file__).resolve().parents[1]


def pad_rows(values,multiple=64):
    if values.ndim!=3 or values.shape[0]!=1 or values.shape[-1]!=1536 or not values.shape[1]:raise ValueError('NPU FFN requires [1,sequence,1536]')
    size=((values.shape[1]+multiple-1)//multiple)*multiple
    padded=np.zeros((1,size,1536),np.float32);padded[:,:values.shape[1]]=values
    return padded


class NPUFeedForward(torch.nn.Module):
    def __init__(self,module,name,core,folder):
        super().__init__();self.original=module;self.name=name;self.core=core;self.folder=folder
        self.compiled=None;self.bucket=None;self.buffer=None;self.actual_devices=[];self.times=[]
    def forward(self,x):
        values=x.detach().float().numpy()
        if values.ndim!=3 or values.shape[0]!=1 or values.shape[-1]!=1536 or values.shape[1]<1:raise ValueError('Unverified NPU FFN input shape')
        size=values.shape[1];bucket=((size+63)//64)*64
        if self.bucket!=bucket:
            self.compiled=None;self.buffer=pad_rows(values)
            path=self.folder/(self.name+'.xml');path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                graph=ov.convert_model(self.original,example_input=torch.from_numpy(self.buffer));graph.reshape({0:list(self.buffer.shape)})
                for i,node in enumerate(graph.get_ordered_ops()):node.set_friendly_name(f'ffn_{i}_{node.get_type_name()}')
                temporary=path.with_name(path.stem+'.tmp.xml');ov.save_model(graph,temporary,compress_to_fp16=True)
                temporary.with_suffix('.bin').replace(path.with_suffix('.bin'));temporary.replace(path)
                del graph
            graph=self.core.read_model(path);graph.reshape({0:list(self.buffer.shape)})
            cache=ROOT/'cache/openvino-npu-ffn-blobs';cache.mkdir(parents=True,exist_ok=True)
            start=time.perf_counter();self.compiled=self.core.compile_model(graph,'NPU',{'CACHE_DIR':str(cache)})
            actual=self.compiled.get_property('EXECUTION_DEVICES');actual=[actual] if isinstance(actual,str) else list(actual)
            if not actual or any(d.split('.')[0]!='NPU' for d in actual):raise RuntimeError(f'Unexpected FFN device {actual}')
            self.actual_devices=actual;self.bucket=bucket;self.original=None
            logging.info('Compiled trained NPU FFN %s bucket=%d in %.3fs',self.name,bucket,time.perf_counter()-start)
            prune_cache(cache,3*1024**3)
        self.buffer.fill(0);self.buffer[:,:size]=values
        start=time.perf_counter();result=self.compiled([self.buffer])[0][:,:size].copy();self.times.append(time.perf_counter()-start)
        if not np.isfinite(result).all():raise RuntimeError(f'Nonfinite trained NPU FFN output {self.name}; no fallback')
        return torch.from_numpy(result)


def load_npu_ffn_generator():
    checkpoint=ROOT/'models/AuK-Flash/auk_flash.safetensors';info=checkpoint.stat()
    signature=hashlib.sha256(Path(__file__).read_bytes()+str((info.st_size,info.st_mtime_ns)).encode()).hexdigest()[:24]
    folder=ROOT/'cache/npu-ffn-ir'/signature;folder.mkdir(parents=True,exist_ok=True)
    (folder/'source.json').write_text(json.dumps(dict(checkpoint=str(checkpoint),source=json.loads((checkpoint.parent/'source.json').read_text()),weight_compression='FP16',row_padding_multiple=64,implementation_signature=signature),indent=2)+'\n')
    config=OmegaConf.to_container(OmegaConf.load(ROOT/'models/AuK-Flash/config.yaml').model.arch,resolve=True);config['attn_backend']='torch';config['checkpoint_activations']=False
    with torch.device('meta'):model=Flux2Edit(**config,latent_dim=64)
    state=load_file(checkpoint);model.load_state_dict({k.removeprefix('transformer.'):v for k,v in state.items() if k.startswith('transformer.')},strict=True,assign=True);del state
    replacements=[(name,module) for name,module in model.named_modules() if isinstance(module,SwiGLUFeedForward)]
    if len(replacements)!=40:raise RuntimeError(f'Expected 40 trained FFNs, got {len(replacements)}')
    core=ov.Core()
    for i,(name,module) in enumerate(replacements):
        parent,_,child=name.rpartition('.');setattr(model.get_submodule(parent),child,NPUFeedForward(module,f'ffn-{i:02}',core,folder))
    return model.eval()
