"""Isolated precision tests replaying Flash's four changing Euler states."""
import argparse,json,subprocess,sys,time,resource
from pathlib import Path
import torch,numpy as np,openvino as ov
p=Path('artifacts/generator')
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--precision',choices=['f32','f16']);a=parser.parse_args()
if not a.precision:
 rows=[]
 for precision in ['f32','f16']:
  try:
   r=subprocess.run([sys.executable,__file__,'--precision',precision],capture_output=True,text=True,timeout=180)
   rows.append(dict(precision=precision,exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr))
  except subprocess.TimeoutExpired:rows.append(dict(precision=precision,error='180-second timeout'))
 (p/'precision-benchmarks.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows));raise SystemExit(0)
f=torch.load(p/'inputs.pt',weights_only=True);ref=torch.load(str(p/'inputs.pt')+'.output.pt',weights_only=True).numpy()
core=ov.Core();m=core.read_model(p/'dynamic-conv2d.xml');m.reshape({k:list(v.shape) for k,v in f.items()})
start=time.perf_counter();cm=core.compile_model(m,'GPU',{'INFERENCE_PRECISION_HINT':a.precision,'EXECUTION_MODE_HINT':'ACCURACY'});ct=time.perf_counter()-start
actual=cm.get_property('EXECUTION_DEVICES')
if not actual or any(d.split('.')[0]!='GPU' for d in actual):raise RuntimeError(actual)
values={k:v.numpy().copy() for k,v in f.items()};times=[];relative=None;finite=True
schedule=[0,.07612049579620361,.2928932309150696,.6173166036605835,1]
for i in range(4):
 values['time']=np.array(schedule[i],np.float32)
 start=time.perf_counter();y=cm(values)[0].copy();times.append(time.perf_counter()-start)
 finite=bool(np.isfinite(y).all())
 if i==0:relative=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)) if finite else None
 if not finite:break
 values['x']=values['x']+(schedule[i+1]-schedule[i])*y
report=dict(precision=a.precision,mode='four_step_flash_euler',execution_devices=list(actual),compile_seconds=ct,inference_seconds=times,cold_seconds=times[0],warm_median_seconds=float(np.median(times[1:])) if len(times)>1 else None,first_step_relative_l2=relative,finite=finite,passed=finite and len(times)==4 and relative<.02,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
(p/f'precision-{a.precision}.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));raise SystemExit(0 if report['passed'] else 1)
