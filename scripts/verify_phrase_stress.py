"""Repeated-speech two-hour DSP stress, explicitly not genuine long-form quality."""
import json,resource,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.leveling import Settings,render
from auk_local.pipeline import fingerprint,atomic_json
from auk_local.pauses import union
out=Path('artifacts/quality-refinement/stress');out.mkdir(parents=True,exist_ok=True)
evidence=json.loads(Path('artifacts/stage5/verification.json').read_text());source=evidence['stress']['render']
base=union([[a,b] for a,b,score,*_ in json.loads(Path('artifacts/stage5/vad.json').read_text())['frames'] if score>=.5])
vad=dict(source_id=evidence['stress']['source']['id'],frames=[[a+i*5,b+i*5,1] for i in range(1440) for a,b in base])
before=fingerprint(source['path']);start=time.monotonic();result=render(source,out,Settings(method='Phrase-Aware Leveling',fallback='retain-edited'),vad)
assert fingerprint(source['path'])==before
assert result['sample_count']==source['sample_count']
atomic_json(out/'evidence.json',dict(fixture='Near-two-hour repeated speech; not genuine long-form narration',manifest=result,wall_seconds=time.monotonic()-start,peak_python_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,peak_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,upstream_unchanged=True,human_listening=False))
print(result['sample_count'],time.monotonic()-start)
