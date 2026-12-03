"""Read existing full-run evidence; exercise cache restart and isolated failure paths."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.pipeline import Pipeline,atomic_json,fingerprint
from auk_local.automation import Orchestrator
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'artifacts/quality-refinement/reliability';out.mkdir(parents=True,exist_ok=True)
full=json.loads((ROOT/'artifacts/quality-refinement/full/comparison.json').read_text());evidence={}
for name,case in full['cases'].items():
    project=Pipeline(case['project']);config=project.data['automation_config'];refresh=Orchestrator(project).run(config,resume=True)
    signatures={k:v.get('signature') for k,v in project.data['automation']['stages'].items()};runs=[]
    for _ in range(2):
        project=Pipeline(project.path);runs.append(Orchestrator(project).run(config,resume=True))
    assert signatures=={k:v.get('signature') for k,v in project.data['automation']['stages'].items()}
    assert all(r['status']=='Completed' for r in runs)
    evidence[name]=dict(engine_refresh=refresh,restarted_consecutive_runs=runs,cache_signatures_unchanged=True)
project=Pipeline(full['cases']['natural-15s']['project']);project.path=out/'cli-project.json';project.save()
source=project.leveling_input;before=fingerprint(source['path'])
for method,authorization in [('Phrase-Aware Leveling',[]),('Automatic Selection',['--authorize-leveling','Phrase-Aware Leveling','--authorize-leveling','Loudness Only'])]:
    cmd=[str(ROOT/'audio-cleanup'),'stage','--project',str(project.path),'--stage','leveling','--leveling-method',method,*authorization]
    p=subprocess.run(cmd,capture_output=True,text=True,check=True);evidence[method]=dict(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp);bad=tmp/'corrupt.wav';bad.write_bytes(b'RIFF corrupt audio')
    p=subprocess.run([str(ROOT/'audio-cleanup'),'create','--project',str(tmp/'invalid.json'),'--input',str(bad)],capture_output=True,text=True)
    assert p.returncode==1;evidence['corrupt_input']=dict(exit_code=p.returncode,result=p.stdout)
    settings=tmp/'settings.json';settings.write_text(json.dumps(dict(model='small',backend='ct2',timing='attention',language='en')))
    p=subprocess.run([str(ROOT/'.venv-transcription/bin/python'),'-m','auk_local.transcription_worker','transcribe',source['path'],str(tmp/'result.json'),str(settings)],env={**os.environ,'XDG_CACHE_HOME':str(tmp/'empty-cache')},capture_output=True,text=True)
    assert p.returncode==1 and 'Missing transcription model' in p.stdout
    assert not (tmp/'result.json').exists();evidence['missing_model']=dict(exit_code=p.returncode,result=p.stdout,existing_models_untouched=True)
assert fingerprint(source['path'])==before;evidence['upstream_unchanged']=True
atomic_json(out/'checks.json',evidence)
print(json.dumps({k:v for k,v in evidence.items() if k not in ('Phrase-Aware Leveling','Automatic Selection')},indent=2))
