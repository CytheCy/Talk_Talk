"""Minimal Intel Vulkan regression: preserve left repeats for two-sided broadcast."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];rows=[]
for args in [[],['--retain-repeat']]:
 command=[str(ROOT/'scripts/with-hardware.sh'),str(ROOT/'build/audio-vulkan/bin/broadcast_probe'),*args]
 result=subprocess.run(command,capture_output=True,text=True,check=False,timeout=60)
 rows.append(dict(flags=args,exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr))
report=ROOT/'artifacts/broadcast-probe-comparison.json';report.write_text(json.dumps(rows,indent=2)+'\n')
if [row['exit_code'] for row in rows]!=[1,0]:raise RuntimeError('Expected original rewrite to fail and explicit repeat to pass: '+str(report))
print('Original rewrite failure reproduced; repaired graph passes on Intel Vulkan')
