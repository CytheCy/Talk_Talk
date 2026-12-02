"""Regression gate: trained cached Vulkan sampler must match uncached Euler replay."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--requests',type=Path,default=ROOT/'artifacts/original-conditioning/requests.json');p.add_argument('--reference',type=Path,default=ROOT/'artifacts/flow-parity/torch/sample.f32');p.add_argument('--model',type=Path,default=ROOT/'models/AuK-GGUF/auk-flash-f16.gguf');p.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/flow-cache-regression');p.add_argument('--existing',action='store_true');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
request=json.loads(a.requests.read_text())[0]['options']
command=[str(ROOT/'build/audio-vulkan/bin/flow_probe'),str(a.model.resolve()),request['conditioning_f32'],request['reference_latents_f32'],request['target_noise_f32'],str(a.output_dir.resolve())]
if not a.existing:
 env=dict(os.environ);env['VK_DRIVER_FILES']='/usr/share/vulkan/icd.d/intel_icd.x86_64.json';env['GGML_VK_VISIBLE_DEVICES']='0'
 with (a.output_dir/'stdout.log').open('w') as out,(a.output_dir/'stderr.log').open('w') as err:
  subprocess.run([str(ROOT/'scripts/with-hardware.sh'),*command],stdout=out,stderr=err,env=env,check=True,timeout=600)
x=np.fromfile(a.output_dir/'sample.f32',dtype='<f4');manual=np.fromfile(a.output_dir/'manual-sample.f32',dtype='<f4');reference=np.fromfile(a.reference,dtype='<f4')
if x.shape!=reference.shape or manual.shape!=reference.shape:raise RuntimeError('Wrong latent shapes')
def relative(v,r):return float(np.linalg.norm(v.astype(np.float64)-r)/np.linalg.norm(r))
finite=bool(np.isfinite(x).all() and np.isfinite(manual).all())
result=dict(model=str(a.model),elements=x.size,finite=finite,cached_vs_uncached_relative_l2=relative(x,manual) if finite else None,cached_vs_torch_relative_l2=relative(x,reference) if finite else None,manual_vs_torch_relative_l2=relative(manual,reference) if finite else None)
result['passed']=finite and result['cached_vs_uncached_relative_l2']<1e-4 and result['cached_vs_torch_relative_l2']<.01
(a.output_dir/'regression.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if not result['passed']:raise SystemExit(1)
