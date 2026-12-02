"""GPU transformer blocks with CPU orchestration and no device fallback."""
from pathlib import Path
import time
import numpy as np
import torch,openvino as ov
from torch.utils._pytree import tree_flatten
from omegaconf import OmegaConf
from safetensors.torch import load_file
from auk.model.flux2_edit import Flux2Edit
ROOT=Path(__file__).resolve().parents[1]

class Block(torch.nn.Module):
    def __init__(self,index,variant='generator-blocks'):
        super().__init__();self.index=index;self.variant=variant;self.compiled=None;self.shapes=None;self.times=[]
    def forward(self,*args,**kwargs):
        flat,_=tree_flatten((args,kwargs));values=[v.detach().contiguous().numpy() for v in flat if isinstance(v,torch.Tensor)]
        shapes=[list(v.shape) for v in values]
        if self.shapes!=shapes:
            self.compiled=None
            core=ov.Core();m=core.read_model(ROOT/f'artifacts/{self.variant}/block-{self.index}.xml')
            m.reshape({f'input_{i}':shape for i,shape in enumerate(shapes)})
            self.compiled=core.compile_model(m,'GPU',{'INFERENCE_PRECISION_HINT':'f32','EXECUTION_MODE_HINT':'ACCURACY'})
            actual=self.compiled.get_property('EXECUTION_DEVICES')
            if not actual or any(d.split('.')[0]!='GPU' for d in actual):raise RuntimeError(actual)
            self.shapes=shapes
        start=time.perf_counter();result=self.compiled(values);out=[torch.from_numpy(v.copy()) for v in result.values()];self.times.append(time.perf_counter()-start)
        return tuple(out) if self.index<10 else out[0]


def load_generator(variant='generator-blocks'):
    cfg=OmegaConf.to_container(OmegaConf.load(ROOT/'models/AuK-Flash/config.yaml').model.arch,resolve=True)
    cfg['attn_backend']='torch';cfg['checkpoint_activations']=False
    with torch.device('meta'):model=Flux2Edit(**cfg,latent_dim=64)
    state=load_file(ROOT/'models/AuK-Flash/auk_flash.safetensors')
    model.load_state_dict({k.removeprefix('transformer.'):v for k,v in state.items() if k.startswith('transformer.')},strict=True,assign=True)
    for i in range(10):model.transformer_blocks[i]=Block(i,variant)
    for i in range(20):model.single_transformer_blocks[i]=Block(i+10,variant)
    return model.eval()

_LINEAR_CORE=ov.Core()

class Linear(torch.nn.Module):
    """Native GPU FP16 linear operation; surrounding Torch operations stay FP32."""
    def __init__(self,module):
        super().__init__();self.weight=np.ascontiguousarray(module.weight.detach().numpy().T.astype(np.float16));self.bias=None if module.bias is None else module.bias.detach().numpy().astype(np.float16);self.in_features=module.in_features;self.out_features=module.out_features;self.compiled=None;self.rows=None
    def forward(self,x):
        from openvino import opset13 as op
        shape=tuple(x.shape);data=np.ascontiguousarray(x.detach().numpy().reshape(-1,self.in_features),dtype=np.float16)
        if self.compiled is None:
            parameter=op.parameter([-1,self.in_features],ov.Type.f16)
            y=op.matmul(parameter,op.constant(self.weight),False,False)
            if self.bias is not None:y=op.add(y,op.constant(self.bias))
            model=ov.Model([y],[parameter]);
            for index,node in enumerate(model.get_ordered_ops()):node.set_friendly_name(f'linear_{index}_{node.get_type_name()}')
            parameter.output(0).get_tensor().set_names({'input'})
            core=_LINEAR_CORE;cache=ROOT/'cache/openvino-linears-fp16';cache.mkdir(parents=True,exist_ok=True);self.compiled=core.compile_model(model,'GPU',{'INFERENCE_PRECISION_HINT':'f16','CACHE_DIR':str(cache)})
            actual=self.compiled.get_property('EXECUTION_DEVICES')
            if not actual or any(d.split('.')[0]!='GPU' for d in actual):raise RuntimeError(actual)
            from .cache import prune_cache
            prune_cache(cache,6*1024**3)
            self.weight=None;self.bias=None
        y=self.compiled([data])[0].copy().astype(np.float32)
        if not np.isfinite(y).all():raise RuntimeError('Nonfinite GPU linear output')
        return torch.from_numpy(y.reshape(*shape[:-1],self.out_features))

def load_linear_generator():
    cfg=OmegaConf.to_container(OmegaConf.load(ROOT/'models/AuK-Flash/config.yaml').model.arch,resolve=True);cfg['attn_backend']='torch';cfg['checkpoint_activations']=False
    with torch.device('meta'):model=Flux2Edit(**cfg,latent_dim=64)
    state=load_file(ROOT/'models/AuK-Flash/auk_flash.safetensors');model.load_state_dict({k.removeprefix('transformer.'):v for k,v in state.items() if k.startswith('transformer.')},strict=True,assign=True)
    for name,module in list(model.named_modules()):
        if isinstance(module,torch.nn.Linear):
            parent,_,key=name.rpartition('.');setattr(model.get_submodule(parent) if parent else model,key,Linear(module))
    return model.eval()
