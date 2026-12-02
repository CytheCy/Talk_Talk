"""Prepare native regression tensors from the real bootstrap generator capture."""
import argparse,json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fixture',type=Path,default=ROOT/'artifacts/generator/inputs.pt');p.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/native-regression-input');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
f=torch.load(a.fixture,weights_only=True);options={}
for key,name in [('x','target_noise_f32'),('ref','reference_latents_f32'),('text','conditioning_f32')]:
 value=f[key].detach().float().contiguous().numpy();path=(a.output_dir/(key+'.f32')).resolve();value.tofile(path);options[name]=str(path)
request=dict(id='000000',text="Remove background noise and preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery.",audio=str(ROOT/'artifacts/reference/input-5s.wav'),options=dict(seed='42',**options))
(a.output_dir/'requests.json').write_text(json.dumps([request],indent=2)+'\n')
