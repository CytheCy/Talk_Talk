"""Real current-default CLI cancellation, CRC recovery, and completed-file reuse."""
import hashlib,json,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'artifacts/recovery-current';p.mkdir(parents=True,exist_ok=True)
output=p/'output.wav';command=[str(ROOT/'auk-local'),'edit','--input',str(ROOT/'artifacts/reference/input-15s.wav'),'--instruction',"Remove background noise and preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery.",'--output',str(output),'--device','hybrid','--seed','42']
with (p/'cancel.stdout').open('w') as out,(p/'cancel.stderr').open('w') as err:
 proc=subprocess.Popen(command,stdout=out,stderr=err);start=time.monotonic()
 while proc.poll() is None:
  if '"event": "vulkan_chunk_complete", "completed": 1' in (p/'cancel.stderr').read_text():proc.send_signal(signal.SIGINT);break
  if time.monotonic()-start>180:proc.terminate();raise RuntimeError('First-chunk timeout')
  time.sleep(.1)
 code=proc.wait(timeout=30)
 if code!=130:raise RuntimeError(f'Cancellation returned {code}, expected 130')
first=next(output.with_name(output.name+'.work').glob('*/000000.wav'));before=hashlib.sha256(first.read_bytes()).hexdigest();mtime=first.stat().st_mtime_ns
with (p/'resume.stdout').open('w') as out,(p/'resume.stderr').open('w') as err:result=subprocess.run(command+['--resume'],stdout=out,stderr=err,check=True,timeout=600)
report=json.loads(Path(str(output)+'.json').read_text())
if first.stat().st_mtime_ns!=mtime or hashlib.sha256(first.read_bytes()).hexdigest()!=before:raise RuntimeError('Completed chunk was regenerated or modified')
if report['gpu_backend']!='vulkan' or report['quality']!='compact':raise RuntimeError('Unexpected default selection')
if report['samples']!=360000 or report['sample_rate']!=24000:raise RuntimeError('Unexpected recovered output duration')
start=time.monotonic()
with (p/'reuse.stdout').open('w') as out,(p/'reuse.stderr').open('w') as err:subprocess.run(command+['--resume'],stdout=out,stderr=err,check=True,timeout=60)
(p/'result.json').write_text(json.dumps(dict(cancel_exit_code=code,resume_exit_code=result.returncode,completed_chunk_sha256=before,completed_chunk_unchanged=True,completed_recording_reuse_seconds=time.monotonic()-start,actual_devices=report['chunks'][0]['devices'],passed=True),indent=2)+'\n')
