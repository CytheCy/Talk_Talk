"""Attach a tensor fixture capture to the unmodified generator forward."""
from pathlib import Path
import torch

def attach(transformer, destination):
    original=transformer.forward
    captured=False
    def forward(*args,**kwargs):
        nonlocal captured
        if not captured:
            fixture={k:v.detach().cpu().clone() for k,v in kwargs.items() if isinstance(v,torch.Tensor)}
            Path(destination).parent.mkdir(parents=True,exist_ok=True)
            torch.save(fixture,destination);captured=True
        output=original(*args,**kwargs)
        if not Path(str(destination)+'.output.pt').exists():torch.save(output.detach().cpu(),str(destination)+'.output.pt')
        return output
    transformer.forward=forward
