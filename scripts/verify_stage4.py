"""Summarize measured long-run evidence and check preview durations and input hashes."""
import json
from pathlib import Path
import sys
from dataclasses import asdict
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.pipeline import audio_info,atomic_json,Event,fingerprint
from auk_local.pauses import detect,PauseSettings,summary
from auk_local.pause_preview import render
from auk_local.preview import render_preview
root=Path(__file__).resolve().parents[1];out=root/'artifacts/stage4'
source=audio_info(out/'stress-30min.wav')
vad=json.loads((out/'stress-vad.json').read_text())
transcript=json.loads((out/'stress-transcript.json').read_text())
started=monotonic();events=detect(vad,source,PauseSettings(),transcript);rules_seconds=monotonic()-started
assert events
for event in events:
    event.validate(source)
    for a,b in event.removal_intervals:
        assert not any(a<w['end'] and w['start']<b for w in transcript['words'])
chosen=([e for e in events if e.estimated_savings>0] or events)[:3]
stats=render(dict(source=source,events=[asdict(e) for e in chosen]),out/'multiple-preview.wav')
import soundfile as sf
assert abs(sf.info(out/'multiple-preview.wav').duration-stats['duration'])<1/source['sample_rate']
# Existing Stage 3 Remove preview includes a 5 ms crossfade overlap.
event=Event(source['id'],'Vocal fillers',2,2.5,stage='fillers',action='Remove')
render_preview(source,event,out/'filler-preview.wav')
expected=min(source['duration'],event.end+1.5)-max(0,event.start-1.5)-(event.end-event.start)-.005
assert abs(sf.info(out/'filler-preview.wav').duration-expected)<1/source['sample_rate']
assert fingerprint(source['path'])==source['id']
atomic_json(out/'verification.json',dict(vad={k:v for k,v in vad.items() if k not in ('frames','speech_intervals')},
    audio_seconds=source['duration'],vad_rtf=vad['processing_seconds']/source['duration'],
    transcription_metrics=transcript['metrics'],transcription_words=len(transcript['words']),transcription_blocks=len(transcript['blocks']),
    pause_rules_seconds=rules_seconds,pause_summary=summary(source,events),preview=stats,
    stage3_preview_expected_seconds=expected,stage3_preview_actual_seconds=sf.info(out/'filler-preview.wav').duration,
    source_hash=source['id'],audible_quality_verified=False))
print((out/'verification.json').read_text())
