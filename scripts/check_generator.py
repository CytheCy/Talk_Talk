import argparse,json,time
from pathlib import Path
import numpy as np,torch,openvino as ov
p=argparse.ArgumentParser();p.add_argument('--device',choices=['CPU','GPU'],required=True);p.add_argument('--model',default='step.xml');a=p.parse_args()
folder=Path('artifacts/generator');f=torch.load(folder/'inputs.pt',weights_only=True);ref=torch.load(str(folder/'inputs.pt')+'.output.pt',weights_only=True).numpy();core=ov.Core()
m=core.read_model(folder/a.model)
start=time.perf_counter();cm=core.compile_model(m,a.device,{'INFERENCE_PRECISION_HINT':'f32','EXECUTION_MODE_HINT':'ACCURACY'});ct=time.perf_counter()-start
inputs={port.any_name:f[port.any_name].numpy() for port in cm.inputs}
start=time.perf_counter();y=cm(inputs)[0].copy();dt=time.perf_counter()-start
r=dict(device=a.device,compile_seconds=ct,infer_seconds=dt,relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),max_abs_error=float(np.abs(y-ref).max()),shapes=[list(y.shape),list(ref.shape)])
(folder/f'{a.device}-{a.model}-accuracy.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
