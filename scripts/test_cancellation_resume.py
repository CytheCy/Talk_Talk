"""Real 15-second inference test: cancel after first chunk, then resume remaining work."""
import json,signal,subprocess,time
from pathlib import Path
p=Path('artifacts/reference');cmd=['./auk-local','edit','--input',str(p/'input-15s.wav'),'--instruction','Remove background noise and preserve the original speaker\'s voice, spoken words, pronunciation, timing, and emotional delivery.','--output',str(p/'hybrid-15s.wav'),'--device','hybrid','--seed','42']
with (p/'cancelled-15s.stdout').open('w') as out,(p/'cancelled-15s.stderr').open('w') as err:
 proc=subprocess.Popen(cmd,stdout=out,stderr=err)
 start=time.monotonic();cancelled=False
 while proc.poll() is None:
  if '"completed": 1' in (p/'cancelled-15s.stderr').read_text():
   proc.send_signal(signal.SIGINT);cancelled=True;break
  if time.monotonic()-start>300:proc.terminate();raise RuntimeError('First chunk timeout')
  time.sleep(1)
 code=proc.wait(timeout=30)
 if not cancelled or code!=130:raise RuntimeError(f'Cancellation failed: {code}')
with (p/'resumed-15s.stdout').open('w') as out,(p/'resumed-15s.stderr').open('w') as err:
 result=subprocess.run(cmd+['--resume'],stdout=out,stderr=err,timeout=900)
 if result.returncode:raise RuntimeError(f'Resume failed: {result.returncode}')
(p/'cancellation-resume.json').write_text(json.dumps(dict(cancel_exit_code=code,resume_exit_code=result.returncode),indent=2)+'\n')
