"""Run eight instruction smoke tests on documented synthetic single-speaker cues.

These do not establish broad reliability on real HVAC, traffic, or room recordings.
All trained encoder/conditioning/generator/decoder stages execute locally.
"""
import copy,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,soundfile as sf,torch,torchaudio
from scipy.signal import fftconvolve,butter,sosfilt
from auk_local.vulkan import VulkanBatchEngine
folder=ROOT/'artifacts/instructions';folder.mkdir(parents=True,exist_ok=True);torch.set_num_threads(6)
clean,sr=sf.read(ROOT/'artifacts/evaluation/clean-5s.wav',dtype='float32');clean=torchaudio.functional.resample(torch.from_numpy(clean),sr,24000).numpy();sr=24000
sf.write(folder/'clean.wav',clean,sr,subtype='FLOAT')
rng=np.random.default_rng(122);noise=rng.normal(size=len(clean)).astype(np.float32);noise=sosfilt(butter(2,3500,fs=sr,output='sos'),noise).astype(np.float32);t=np.arange(len(clean))/sr
rms=lambda x:float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def add(cue,snr=15):return (clean+cue*(rms(clean)/(10**(snr/20)*max(rms(cue),1e-12)))).astype(np.float32)
hvac=noise*.2+np.sin(2*np.pi*100*t)+.3*np.sin(2*np.pi*200*t)
passing=sosfilt(butter(2,900,fs=sr,output='sos'),noise)*np.sin(np.pi*np.minimum(t/5,1))**2
rir=np.zeros(int(sr*.4),np.float32);rir[0]=1
for delay,amplitude in [(37,.3),(83,.2),(127,.14),(211,.08)]:rir[int(delay*sr/1000)]=amplitude
reverb=fftconvolve(clean,rir)[:len(clean)].astype(np.float32)
impacts=noise*.05
for offset in [1.,2.3,3.7]:
 start=int(offset*sr);pulse=np.hanning(int(.025*sr))*rng.normal(size=int(.025*sr));impacts[start:start+len(pulse)]+=pulse
cases=[('background','Remove background noise.',add(noise),'simulated colored broadband noise'),('air-conditioner','Remove air conditioner noise.',add(hvac),'simulated broadband noise plus 100/200 Hz hum; no real HVAC recording'),('passing-vehicle','Remove passing vehicle noise.',add(passing),'simulated lowpass passing envelope; no real vehicle recording'),('reverberation','Reduce room reverberation.',reverb,'synthetic four-reflection room impulse response'),('voice-isolation','Isolate the voice and remove other environmental sounds.',add(noise),'one speaker plus colored noise; no second speaker'),('clarity','Enhance speech clarity.',add(noise),'colored broadband noise'),('studio','Enhance the vocal to studio quality.',(reverb+.1*(add(noise)-clean)).astype(np.float32),'synthetic reflections plus colored noise'),('environment','Remove unwanted environmental sounds.',add(impacts),'synthetic short noise impacts plus colored background')]
encoder=VulkanBatchEngine('hybrid',quality='compact');devices=copy.deepcopy(encoder.devices)
requests=[];manifest=[];target=torch.randn((1,250,64),generator=torch.Generator().manual_seed(42)).numpy().astype('<f4');target.tofile(folder/'target-noise.f32')
for index,(name,instruction,audio,cue) in enumerate(cases):
 path=folder/f'input-{name}.wav';sf.write(path,audio,sr,subtype='FLOAT');begin=time.perf_counter();latents=encoder.latents(audio,42);latents.tofile(folder/f'{name}-reference.f32');seconds=time.perf_counter()-begin
 instruction+=" Preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery."
 requests.append(dict(id=name,text=instruction,audio=str(path),options={'seed':'42','reference_latents_f32':str(folder/f'{name}-reference.f32'),'target_noise_f32':str(folder/'target-noise.f32')}))
 manifest.append(dict(name=name,instruction=instruction,cue=cue,encoder_seconds=seconds,devices=devices,seed=42))
sequence=folder/'requests.json';sequence.write_text(json.dumps(requests,indent=2)+'\n');(folder/'cases.json').write_text(json.dumps(manifest,indent=2)+'\n')
env=dict(os.environ);env.update(VK_DRIVER_FILES='/usr/share/vulkan/icd.d/intel_icd.x86_64.json',GGML_VK_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',HF_HOME=str(ROOT/'cache/huggingface'),XDG_CACHE_HOME=str(ROOT/'cache'))
command=[sys.executable,str(ROOT/'scripts/run_measured.py'),'--report',str(folder/'resources.json'),'--min-available-gib','4','--',str(ROOT/'build/audio-vulkan/bin/audiocpp_cli'),'--task','gen','--family','auk','--model',str(ROOT/'models/AuK-GGUF/auk-flash-q8_0.gguf'),'--model-spec-override',str(ROOT/'config/auk-external-latents.json'),'--backend','vulkan','--device','0','--threads','6','--session-option','auk.variant=flash','--session-option','auk.model_gguf=auk-flash-q8_0.gguf','--session-option','auk.qwen_gguf=qwen2.5-omni-3b-q8_0.gguf','--request-sequence',str(sequence),'--out-dir',str(folder/'output'),'--log-file',str(folder/'runtime.log')]
with (folder/'stdout.log').open('w') as out,(folder/'stderr.log').open('w') as err:subprocess.run(command,env=env,stdout=out,stderr=err,check=True)
if 'Intel(R) Graphics (MTL)' not in (folder/'stderr.log').read_text():raise RuntimeError('Intel Vulkan device verification failed')
results=[]
for row in manifest:
 name=row['name'];quality=folder/f'quality-{name}.json'
 with (folder/f'evaluate-{name}.log').open('w') as out:subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_speech.py'),'--clean',str(folder/'clean.wav'),'--input',str(folder/f'input-{name}.wav'),'--output',str(folder/f'output/{name}.wav'),'--transcript',str(ROOT/'artifacts/evaluation/input-5s.json'),'--report',str(quality)],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
 row['quality']=json.loads(quality.read_text());row['reliability']='single_synthetic_fixture_only';results.append(row)
 (folder/'results.json').write_text(json.dumps(dict(results=results,not_demonstrated=['filler word removal: no validated filler fixture or native capability','pause shortening: application currently preserves exact duration'],requires_subjective_listening=True),indent=2)+'\n')
 print(json.dumps(dict(event='instruction_evaluated',name=name)),flush=True)
