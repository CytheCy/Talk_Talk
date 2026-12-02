"""Run the unquantized Qwen ablation only after checkpoint integrity verification."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--local-original',action='store_true');args=parser.parse_args();label='qwen-original' if args.local_original else 'qwen-bf16'
ready=ROOT/('artifacts/qwen-original-conversion.json' if args.local_original else 'artifacts/qwen-bf16-integrity.json');start=time.monotonic()
while not ready.exists():
 if time.monotonic()-start>3600:raise RuntimeError('Verified BF16 checkpoint was not ready within one hour')
 time.sleep(2)
if not json.loads(ready.read_text()).get('passed'):raise RuntimeError('Checkpoint integrity gate failed')
metadata=json.loads(ready.read_text());model_name=metadata['filename']
p=ROOT/'artifacts'/label;p.mkdir(exist_ok=True)
requests=json.loads(next((ROOT/'artifacts/reference/vulkan-f16-15s.wav.work').rglob('vulkan-requests.json')).read_text());(p/'requests.json').write_text(json.dumps(requests,indent=2)+'\n')
env=dict(os.environ);env['VK_DRIVER_FILES']='/usr/share/vulkan/icd.d/intel_icd.x86_64.json';env['GGML_VK_VISIBLE_DEVICES']='0';env['HF_HUB_OFFLINE']='1';env['HF_HOME']=str(ROOT/'cache/huggingface');env['XDG_CACHE_HOME']=str(ROOT/'cache')
command=[str(ROOT/'scripts/with-hardware.sh'),sys.executable,str(ROOT/'scripts/run_measured.py'),'--report',str(p/'resources.json'),'--min-available-gib','4','--',str(ROOT/'build/audio-vulkan/bin/audiocpp_cli'),'--task','gen','--family','auk','--model',str(ROOT/'models/AuK-GGUF/auk-flash-f16.gguf'),'--model-spec-override',str(ROOT/'config/auk-external-latents.json'),'--backend','vulkan','--device','0','--threads','6','--session-option','auk.variant=flash','--session-option','auk.model_gguf=auk-flash-f16.gguf','--session-option','auk.qwen_gguf='+model_name,'--request-sequence',str(p/'requests.json'),'--out-dir',str(p/'audio'),'--log-file',str(p/'runtime.log')]
with (p/'stdout.log').open('w') as out,(p/'stderr.log').open('w') as err:subprocess.run(command,env=env,cwd=ROOT,stdout=out,stderr=err,check=True,timeout=600)
sys.path.insert(0,str(ROOT));import soundfile as sf
from auk_local.audio import stitch,windows
spans=list(windows(360000,120000,12000));chunks=[]
for i,(s,e) in enumerate(spans):
 y,sr=sf.read(p/f'audio/{i:06}.wav',dtype='float32')
 if sr!=24000 or len(y)!=120000:raise RuntimeError('Unexpected decoder output shape')
 chunks.append((s,y[:e-s]))
output=ROOT/f'artifacts/reference/vulkan-{label}-15s.wav';sf.write(output,stitch(chunks,360000,12000),24000,subtype='FLOAT')
with (p/'quality.log').open('w') as out:subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_speech.py'),'--clean',str(ROOT/'artifacts/reference/input-15s.wav'),'--input',str(ROOT/'artifacts/reference/input-15s.wav'),'--output',str(output),'--report',str(p/'quality.json')],env=env,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=300)
