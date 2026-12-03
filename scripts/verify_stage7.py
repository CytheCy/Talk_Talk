"""Measured Stage 7 export stress and explicit Stage 6 regression fallback."""
import json,sys,time,resource
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.pipeline import Pipeline,atomic_json,fingerprint
from auk_local.leveling import render,Settings
from auk_local.exporting import ExportSettings,export_project,verify_bundle
out=Path('artifacts/stage7');prior=json.loads(Path('artifacts/stage6/verification.json').read_text());source=prior['fresh_pipeline']['edited'];vad=json.loads(Path('artifacts/stage6/fresh-vad.json').read_text());before=fingerprint(source['path'])
fallback=render(source,out/'fallback',replace(Settings(),fallback='retain-edited'),vad)
assert fallback['fallback'] and fingerprint(fallback['path'])==before
atomic_json(out/'fallback-evidence.json',fallback)
stress=json.loads(Path(prior['stress']['manifest']).read_text());p=Pipeline(out/'stress-project.json');p.data['stages']['editing']=dict(status='complete',output=dict(id=stress['source_id']));p.data['stages']['leveling']=dict(status='complete',output=stress);p.save()
start=time.monotonic();original=fingerprint(stress['path'])
result=export_project(p,out/'stress-export','two-hour-repeated-speech',[ExportSettings(),ExportSettings(format='mp3',codec='libmp3lame',bitrate=128)],confirm=True,collision='rename',companions=['words.json','timeline.json','measurements.json'])
assert verify_bundle(result['directory']);assert fingerprint(stress['path'])==original
atomic_json(out/'stress-evidence.json',dict(version=1,elapsed_seconds=time.monotonic()-start,peak_python_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,peak_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,result=result,source_unchanged=True,fixture='Repeated speech; not genuine long-form narration',human_listening=False))
print(result['directory'])
