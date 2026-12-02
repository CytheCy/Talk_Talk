"""Cancel the native hybrid batch after one chunk and verify successful resume."""
import json,signal,subprocess,time
from pathlib import Path
p=Path('artifacts/reference');cmd=['./auk-local','edit','--input',str(p/'input-15s.wav'),'--instruction','Remove background noise and preserve the original speaker\'s voice, spoken words, pronunciation, timing, and emotional delivery.','--output',str(p/'vulkan-hybrid-15s.wav'),'--device','hybrid','--gpu-backend','vulkan','--quality','compact','--seed','42']
with (p/'vulkan-cancel.stdout').open('w') as out,(p/'vulkan-cancel.stderr').open('w') as err:
 proc=subprocess.Popen(cmd,stdout=out,stderr=err);start=time.monotonic()
 while proc.poll() is None:
  text=(p/'vulkan-cancel.stderr').read_text()
  if '"event": "vulkan_chunk_complete", "completed": 1' in text:proc.send_signal(signal.SIGINT);break
  if time.monotonic()-start>180:proc.terminate();raise RuntimeError('Cancellation timeout')
  time.sleep(.1)
 code=proc.wait(timeout=30)
 if code!=130:raise RuntimeError(f'Unexpected cancellation exit {code}')
with (p/'vulkan-resume.stdout').open('w') as out,(p/'vulkan-resume.stderr').open('w') as err:
 result=subprocess.run(cmd+['--resume'],stdout=out,stderr=err,timeout=600)
 if result.returncode:raise RuntimeError(f'Resume failed {result.returncode}')
(p/'vulkan-recovery.json').write_text(json.dumps(dict(cancel_exit_code=code,resume_exit_code=result.returncode),indent=2)+'\n')
