"""Compare all 40 trained NPU FFNs in the complete original generator forward."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from auk_local.npu_ffn import load_npu_ffn_generator,NPUFeedForward
folder=ROOT/'artifacts/npu-ffn-generator';folder.mkdir(exist_ok=True);torch.set_num_threads(6)
fixture=torch.load(ROOT/'artifacts/generator/inputs.pt',weights_only=True);reference=torch.load(ROOT/'artifacts/generator/inputs.pt.output.pt',weights_only=True).numpy()
model=load_npu_ffn_generator();rows=[]
with torch.inference_mode():
 for iteration in range(4):
  start=time.perf_counter();output=model(**fixture,cache=False).numpy();seconds=time.perf_counter()-start
  finite=bool(np.isfinite(output).all());error=float(np.linalg.norm(output-reference)/np.linalg.norm(reference)) if finite else None
  ffn=[m for m in model.modules() if isinstance(m,NPUFeedForward)]
  rows.append(dict(iteration=iteration,seconds=seconds,finite=finite,relative_l2=error,trained_npu_ffns=len(ffn),actual_devices=[m.actual_devices for m in ffn],buckets=[m.bucket for m in ffn],passed=finite and error<.02))
  (folder/'result.json').write_text(json.dumps(dict(generator_orchestration='CPU FP32',feed_forward='NPU, 40 trained FFNs',audio_equivalence_not_established=True,results=rows),indent=2)+'\n');print(rows[-1],flush=True)
  if not rows[-1]['passed']:raise RuntimeError('Trained NPU generator parity gate failed')
