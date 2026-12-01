import json,time
from pathlib import Path
import torch,numpy as np,openvino as ov
p=Path('artifacts/generator');f=torch.load(p/'inputs.pt',weights_only=True);ref=torch.load(str(p/'inputs.pt')+'.output.pt',weights_only=True).numpy();c=ov.Core();m=c.read_model(p/'step-decomposed.xml');rows=[]
for hint in ['f32','f16']:
 start=time.perf_counter();cm=c.compile_model(m.clone(),'GPU',{'INFERENCE_PRECISION_HINT':hint});ct=time.perf_counter()-start
 args={i.any_name:f[i.any_name].numpy() for i in cm.inputs};times=[]
 for _ in range(4):
  start=time.perf_counter();y=cm(args)[0].copy();times.append(time.perf_counter()-start)
 rel=float(np.linalg.norm(y-ref)/np.linalg.norm(ref));row=dict(precision=hint,compile_seconds=ct,cold_seconds=times[0],warm_median_seconds=float(np.median(times[1:])),relative_l2=rel,passed=rel<.02)
 rows.append(row);(p/'precision-benchmarks.json').write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
