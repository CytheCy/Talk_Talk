"""Isolate conditioning and flow using identical trained tensors; no CPU fallback."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-capture',action='store_true');a=p.parse_args()
folder=ROOT/'artifacts'/('native-conditioning' if a.native_capture else 'external-conditioning');folder.mkdir(parents=True,exist_ok=True)
requests=json.loads((ROOT/'artifacts/original-conditioning/requests.json').read_text())
if a.native_capture:
 requests=requests[:1]
 for request in requests:request['options'].pop('conditioning_f32');request['options']['capture_conditioning_f32']=str(folder/'conditioning.f32')
for request in requests:request['options']['generated_latents_f32']=str(folder/(request['id']+'-latents.f32'))
sequence=folder/'requests.json';sequence.write_text(json.dumps(requests,indent=2)+'\n')
env=dict(os.environ);env.update(VK_DRIVER_FILES='/usr/share/vulkan/icd.d/intel_icd.x86_64.json',GGML_VK_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',HF_HOME=str(ROOT/'cache/huggingface'),XDG_CACHE_HOME=str(ROOT/'cache'))
command=[str(ROOT/'scripts/with-hardware.sh'),sys.executable,str(ROOT/'scripts/run_measured.py'),'--report',str(folder/'resources.json'),'--min-available-gib','4','--',str(ROOT/'build/audio-vulkan/bin/audiocpp_cli'),'--task','gen','--family','auk','--model',str(ROOT/'models/AuK-GGUF/auk-flash-f16.gguf'),'--model-spec-override',str(ROOT/'config/auk-external-latents.json'),'--backend','vulkan','--device','0','--threads','6','--session-option','auk.variant=flash','--session-option','auk.model_gguf=auk-flash-f16.gguf','--session-option','auk.qwen_gguf=qwen2.5-omni-3b-original.gguf','--request-sequence',str(sequence),'--out-dir',str(folder/'audio'),'--log-file',str(folder/'runtime.log')]
with (folder/'stdout.log').open('w') as out,(folder/'stderr.log').open('w') as err:subprocess.run(command,env=env,stdout=out,stderr=err,check=True,timeout=600)
import numpy as np,soundfile as sf
if a.native_capture:
 actual=np.fromfile(folder/'conditioning.f32',dtype='<f4');ref=np.fromfile(ROOT/'artifacts/original-conditioning/000000-conditioning.f32',dtype='<f4')
 result=dict(actual_shape=list(actual.shape),reference_shape=list(ref.shape))
 if actual.shape==ref.shape:result.update(relative_l2=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref)),max_abs_error=float(abs(actual-ref).max()))
 (folder/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
else:
 from auk_local.audio import stitch,windows
 chunks=[]
 for i,(start,end) in enumerate(windows(360000,120000,12000)):
  y,sr=sf.read(folder/f'audio/{i:06}.wav',dtype='float32')
  if sr!=24000 or len(y)!=120000:raise RuntimeError('Unexpected decoder shape')
  chunks.append((start,y[:end-start]))
 output=folder/'output-15s.wav';sf.write(output,stitch(chunks,360000,12000),24000,subtype='FLOAT')
 with (folder/'quality.log').open('w') as out:subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_speech.py'),'--clean',str(ROOT/'artifacts/reference/input-15s.wav'),'--input',str(ROOT/'artifacts/reference/input-15s.wav'),'--output',str(output),'--report',str(folder/'quality.json')],env=env,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=300)
