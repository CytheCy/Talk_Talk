"""Ablation on cached real speech, without new inference or changed inputs."""
from pathlib import Path
from dataclasses import replace
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.leveling import Settings,PRESETS,render,regions,measure,_write_envelope
from auk_local.pipeline import atomic_json,fingerprint
out=Path('artifacts/stage7');out.mkdir(exist_ok=True)
evidence=json.loads(Path('artifacts/stage6/verification.json').read_text());source=evidence['fresh_pipeline']['edited'];vad=json.loads(Path('artifacts/stage6/fresh-vad.json').read_text())
s=Settings();variants={'dynamic-only':replace(s,compression=False,loudness=False),'compression-only':replace(s,dynamic=False,loudness=False),'loudness-only':replace(s,dynamic=False,compression=False),'speech-aware-only':replace(s,compression=False,loudness=False,max_gain_db=0),'combined':s,**{k:Settings(**v) for k,v in PRESETS.items()}}
results={}
for name,setting in variants.items():
    if name=='speech-aware-only':
        speech,protected,method=regions(source,vad);path=out/'speech-aware-only.wav'
        envelope=_write_envelope(source['path'],source['path'],path,setting,speech,protected,None)
        m=dict(input_measurements=measure(source['path'],speech),output_measurements=measure(path,speech),warnings=[],path=str(path),filter_chain='identity candidate + speech-aware protection/envelope only',speech_evidence=method,normalization_mode='disabled')
    else:m=render(source,out/'regression',setting,vad)
    results[name]=dict(input=m['input_measurements'],output=m['output_measurements'],warnings=m['warnings'],path=m['path'],filter_chain=m['filter_chain'],speech_evidence=m['speech_evidence'],normalization_mode=m['normalization_mode'])
    print(name,results[name]['input']['speech_variation_db'],results[name]['output']['speech_variation_db'],flush=True)
atomic_json(out/'regression.json',dict(version=1,source=source,source_hash_after=fingerprint(source['path']),results=results,human_listening=False))
