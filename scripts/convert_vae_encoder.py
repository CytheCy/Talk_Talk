#!/usr/bin/env python3
"""Export the complete trained AuK encoder and compare explicit device outputs."""
import argparse
import json
from pathlib import Path
import resource
import time
import numpy as np
import openvino as ov
import soundfile as sf
import torch
from safetensors.torch import load_file
from auk.model.vae.bigvgan_flow_vae import Encoder

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',choices=['CPU','GPU','NPU'],required=True)
p.add_argument('--seconds',type=int,default=5)
p.add_argument('--precision',choices=['f32','f16'],default='f32')
a=p.parse_args()
torch.set_num_threads(4)
root=Path(__file__).resolve().parents[1]
folder=root/'artifacts/trained-encoder';folder.mkdir(exist_ok=True)
encoder=Encoder(out_channels=64,use_vae=True,down_sample_factors=[2,2,2,3,4,5]).eval()
state=load_file(root/'models/AuK-Flash/vae.safetensors')
encoder.load_state_dict({k.removeprefix('audio_encoder.'):v for k,v in state.items() if k.startswith('audio_encoder.')},strict=True)
del state
for module in encoder.modules():
    try:torch.nn.utils.remove_weight_norm(module)
    except ValueError:pass
fixture=next((root/'upstream/AuK/assets/demo-input-audio').rglob('*.wav'))
y,sr=sf.read(fixture,dtype='float32',always_2d=True)
y=torch.from_numpy(y.mean(axis=1).copy())[None]
if sr != 24000:
    import torchaudio
    y=torchaudio.functional.resample(y,sr,24000)
y=torch.nn.functional.pad(y,(0,max(0,a.seconds*24000-y.shape[-1])))[:,:a.seconds*24000]
x=y[None].contiguous()
start=time.perf_counter()
with torch.inference_mode():reference=encoder(x).numpy()
reference_seconds=time.perf_counter()-start
np.save(folder/'input.npy',x.numpy());np.save(folder/'reference.npy',reference)
start=time.perf_counter()
model=ov.convert_model(encoder,example_input=x.clone(),input=[list(x.shape)])
conversion=time.perf_counter()-start
ov.save_model(model,folder/'encoder.xml',compress_to_fp16=False)
core=ov.Core()
start=time.perf_counter();compiled=core.compile_model(model,a.device,{'INFERENCE_PRECISION_HINT':a.precision});compile_seconds=time.perf_counter()-start
actual=compiled.get_property('EXECUTION_DEVICES');actual=[actual] if isinstance(actual,str) else list(actual)
if not actual or any(d.split('.')[0]!=a.device for d in actual):raise RuntimeError(actual)
times=[]
for _ in range(4):
    start=time.perf_counter();out=compiled([x.numpy()])[0].copy();times.append(time.perf_counter()-start)
np.save(folder/f'{a.device}-output.npy',out)
error=np.abs(reference-out)
report=dict(device=a.device,execution_devices=actual,input_shape=list(x.shape),output_shape=list(out.shape),conversion_seconds=conversion,compile_seconds=compile_seconds,torch_seconds=reference_seconds,cold_seconds=times[0],warm_median_seconds=float(np.median(times[1:])),max_abs_error=float(error.max()),rmse=float(np.sqrt((error**2).mean())),relative_l2=float(np.linalg.norm(error)/np.linalg.norm(reference)),finite=bool(np.isfinite(out).all()),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,loaded_libraries=sorted({l.split()[-1] for l in Path('/proc/self/maps').read_text().splitlines() if '.so' in l}),system_memory=Path('/proc/meminfo').read_text())
report['passed']=report['finite'] and report['relative_l2']<.02
(folder/f'{a.device}.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if not report['passed']:raise SystemExit(1)
