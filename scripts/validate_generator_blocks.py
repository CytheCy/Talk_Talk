"""Check trained partition parity and repeated four-step generator execution."""
import argparse,sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from auk_local.blocks import load_generator,load_linear_generator
parser=argparse.ArgumentParser();parser.add_argument('--variant',default='generator-blocks');a=parser.parse_args();p=Path('artifacts')/a.variant;p.mkdir(parents=True,exist_ok=True);f=torch.load('artifacts/generator/inputs.pt',weights_only=True);ref=torch.load('artifacts/generator/inputs.pt.output.pt',weights_only=True).numpy();torch.set_num_threads(4)
m=load_linear_generator() if a.variant=='generator-linears' else load_generator(a.variant);rows=[]
with torch.inference_mode():
 for iteration in range(8):
  start=time.perf_counter();y=m(**f,cache=False).numpy();seconds=time.perf_counter()-start
  rel=float(np.linalg.norm(y-ref)/np.linalg.norm(ref));r=dict(iteration=iteration,seconds=seconds,relative_l2=rel,passed=bool(np.isfinite(y).all() and rel<.02));rows.append(r)
  print(r,flush=True);(p/'parity-repeat.json').write_text(json.dumps(rows,indent=2)+'\n')
  if not r['passed']:raise SystemExit(1)
