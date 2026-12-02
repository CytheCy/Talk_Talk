"""Run real sequential AuK edits and offline quality proxies on the pinned corpus."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
INSTRUCTION="Remove background noise and preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery."
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--durations',nargs='+',type=int,default=[5,15,30,60])
 p.add_argument('--asr-sample-duration',type=float,help='Evaluate complete utterances near beginning/middle/end; coverage is explicit')
 p.add_argument('--device',default='hybrid');p.add_argument('--gpu-backend',choices=['openvino','vulkan'],default='openvino')
 p.add_argument('--quality',choices=['reference','compact','balanced'],default='reference');p.add_argument('--output-dir',type=Path)
 a=p.parse_args();folder=a.output_dir or ROOT/f'artifacts/recordings-{a.device}-{a.gpu_backend}-{a.quality}';folder.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ);env.update(HF_HUB_OFFLINE='1',HF_HOME=str(ROOT/'cache/huggingface'),XDG_CACHE_HOME=str(ROOT/'cache'))
 rows=[]
 try:
  for seconds in a.durations:
   if seconds not in [5,15,30,60,300,900,1800]:raise ValueError('Duration must identify a prepared evaluation fixture')
   source=ROOT/f'artifacts/evaluation/input-{seconds}s.wav';clean=ROOT/f'artifacts/evaluation/clean-{seconds}s.wav';transcript=source.with_suffix('.json')
   output=folder/f'output-{seconds}s.wav';telemetry=folder/f'resources-{seconds}s.json';quality=folder/f'quality-{seconds}s.json'
   if not all(p.exists() for p in [source,clean,transcript]):raise FileNotFoundError('Prepare the pinned corpus with prepare_evaluation_corpus.py first')
   command=[sys.executable,str(ROOT/'scripts/run_measured.py'),'--report',str(telemetry),'--min-available-gib','4','--',str(ROOT/'auk-local'),'edit','--input',str(source),'--output',str(output),'--instruction',INSTRUCTION,'--device',a.device,'--gpu-backend',a.gpu_backend,'--quality',a.quality,'--seed','42','--resume']
   print(json.dumps(dict(event='recording_started',seconds=seconds)),flush=True)
   with (folder/f'edit-{seconds}s.stdout').open('w') as out,(folder/f'edit-{seconds}s.stderr').open('w') as err:subprocess.run(command,env=env,cwd=ROOT,stdout=out,stderr=err,check=True)
   with (folder/f'evaluate-{seconds}s.log').open('w') as out:subprocess.run([sys.executable,str(ROOT/'scripts/run_measured.py'),'--report',str(folder/f'evaluation-resources-{seconds}s.json'),'--min-available-gib','4','--',sys.executable,str(ROOT/'scripts/evaluate_speech.py'),'--clean',str(clean),'--input',str(source),'--output',str(output),'--transcript',str(transcript),'--report',str(quality)]+(['--asr-sample-duration',str(a.asr_sample_duration)] if a.asr_sample_duration is not None else []),env=env,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
   import numpy as np,soundfile as sf
   x,sr=sf.read(source,dtype='float32');y,out_sr=sf.read(output,dtype='float32')
   valid=sr==out_sr and len(x)==len(y) and y.ndim==1 and bool(np.isfinite(y).all())
   metadata=json.loads(transcript.read_text());timing=json.loads(telemetry.read_text());samples=timing['samples'];report=json.loads(Path(str(output)+'.json').read_text())
   rows.append(dict(seconds=seconds,duration_and_finiteness_passed=valid,actual_devices=report['chunks'][0]['devices'],total_seconds=report['total_seconds'],real_time_factor=report['total_seconds']/seconds,process_seconds=timing['total_seconds'],peak_system_used_bytes=max(s['system_used_bytes'] for s in samples),peak_process_rss_bytes=max(s['rss_bytes'] for s in samples),swap_growth_bytes=max(s['swap_used_bytes'] for s in samples)-samples[0]['swap_used_bytes'],source_utterances_repeated=metadata['source_utterances_repeated'],quality=json.loads(quality.read_text()),subjective_listening_accepted=False))
   print(json.dumps(dict(event='recording_complete',seconds=seconds,duration_and_finiteness_passed=valid)),flush=True)
   if not valid:raise RuntimeError('Generated audio failed duration/finiteness gate')
 finally:
  temporary=folder/'results.json.part';temporary.write_text(json.dumps(dict(device=a.device,gpu_backend=a.gpu_backend,quality=a.quality,results=rows),indent=2)+'\n');temporary.replace(folder/'results.json')
if __name__=='__main__':main()
