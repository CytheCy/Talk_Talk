"""Compare the trained CPU and NPU hybrid reference-latent handoff."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,soundfile as sf
from auk_local.vulkan import VulkanBatchEngine
p=Path('artifacts/trained-encoder/vulkan-handoff');p.mkdir(exist_ok=True)
x,sr=sf.read('artifacts/reference/input-5s.wav',dtype='float32')
cpu=VulkanBatchEngine('hybrid',{'vae_encoder':'CPU'});reference=cpu.latents(x,42)
npu=VulkanBatchEngine('hybrid');out=npu.latents(x,42)
reference.tofile(p/'cpu.f32');out.tofile(p/'npu.f32');rel=float(np.linalg.norm(out-reference)/np.linalg.norm(reference))
r=dict(relative_l2=rel,max_abs_error=float(np.abs(out-reference).max()),shape=list(out.shape),seed=42,passed=rel<.002,devices=npu.devices)
(p/'comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if not r['passed']:raise SystemExit(1)
instruction="Remove background noise and preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery."
requests=[dict(id=name,text=instruction,audio=str(Path('artifacts/reference/input-5s.wav').resolve()),options={'seed':'42','reference_latents_f32':str((p/f'{name}.f32').resolve())}) for name in ['cpu','npu']]
(p/'requests.json').write_text(json.dumps(requests,indent=2)+'\n')
