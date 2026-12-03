"""CLI cache, manual stage execution, assisted review, cancellation and restart."""
import json,sys,subprocess,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.pipeline import Pipeline,atomic_json,fingerprint
from auk_local.automation import Orchestrator
from auk_local.exporting import verify_bundle
out=Path('artifacts/stage7');p=Pipeline(out/'final-run/project.json');config=json.loads((out/'automatic.json').read_text());result={}
start=time.monotonic();signatures={k:v.get('signature') for k,v in p.data['automation']['stages'].items()};result['cached_run']=Orchestrator(p).run(config,resume=True);result['cached_seconds']=time.monotonic()-start
result['cache_signatures_unchanged']=signatures=={k:v.get('signature') for k,v in p.data['automation']['stages'].items()};assert result['cache_signatures_unchanged']
# Manual service path exercises every individual stage with verified cached inputs.
result['manual']={s:Orchestrator(p).run({**config,'mode':'manual'},only=s) for s in config.get('enabled',['noise','unwanted','fillers','pauses','editing','leveling','export'])}
p.data['automation']['stages']['export']['status']='Outdated';p.save()
assisted={**config,'mode':'assisted','review_stops':['before-export']};result['assisted_stop']=Orchestrator(p).run(assisted);assert result['assisted_stop']['status']=='Awaiting review'
p=Pipeline(p.path);result['assisted_resume_after_restart']=Orchestrator(p).run(assisted,resume=True);assert result['assisted_resume_after_restart']['status']=='Completed'
# Cancel a real long export process and ensure private work and partial files disappear.
cmd=['./audio-cleanup','export','--project',str(out/'stress-project.json'),'--output-dir',str(out/'cancelled'),'--filename','cancel-test','--confirm-warnings']
proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);time.sleep(1);proc.terminate();stdout,stderr=proc.communicate(timeout=20);result['cancelled_exit']=proc.returncode;result['cancelled_status']=stdout[-1000:];assert proc.returncode==130
result['cancelled_private_directories']=list(map(str,(out/'cancelled').glob('.export-*')));assert not result['cancelled_private_directories'];assert not (out/'cancelled/cancel-test').exists()
result['successful_exports_intact']=all(verify_bundle(e['path']) for e in p.data['exports']);assert result['successful_exports_intact']
result['integrity']={a['path']:fingerprint(a['path']) for a in [p.data['original'],p.active,p.leveling_input,p.export_input]};result['leveling_fallback']=p.export_input['fallback'];atomic_json(out/'workflows.json',result)
print(json.dumps({k:v for k,v in result.items() if k!='leveling_fallback'},indent=2))
