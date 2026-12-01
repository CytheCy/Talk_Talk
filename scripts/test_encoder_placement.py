"""Measure cumulative precision and transfer cost for verified trained encoder partitions."""
import json,time
from pathlib import Path
import numpy as np,openvino as ov
p=Path('artifacts/trained-encoder');core=ov.Core();x=np.load(p/'input.npy');ref=np.load(p/'reference.npy');reports=[]
for npu_start in [20,18,17,15]:
    y=x.copy();compile_seconds=0;seconds=0;placements=[]
    for index in range(21):
        if index in [1,4,7,10,13,16,19]:
            y=np.where(y>=0,y,y*.2);continue
        device='NPU' if index>=npu_start else 'GPU'
        cfg={} if device=='NPU' else {'INFERENCE_PRECISION_HINT':'f32'}
        start=time.perf_counter();cm=core.compile_model(str(p/f'stage-{index}.xml'),device,cfg);compile_seconds+=time.perf_counter()-start
        actual=cm.get_property('EXECUTION_DEVICES');actual=[actual] if isinstance(actual,str) else list(actual)
        if any(d.split('.')[0]!=device for d in actual):raise RuntimeError(actual)
        start=time.perf_counter();y=cm([y])[0].copy();seconds+=time.perf_counter()-start
        placements.append(dict(stage=index,device=device));del cm
    rel=float(np.linalg.norm(y-ref)/np.linalg.norm(ref));report=dict(npu_start=npu_start,relative_l2=rel,passed=rel<.02,compile_seconds=compile_seconds,inference_with_host_transfers_seconds=seconds,placements=placements)
    reports.append(report);(p/'placement-tests.json').write_text(json.dumps(reports,indent=2)+'\n');print(report,flush=True)
