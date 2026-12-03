"""Isolated Stage 5 worker; JSON protocol and cooperative SIGTERM cancellation."""
import json
from pathlib import Path
import signal
import sys
from threading import Event
from .edit_plan import compile_plan, RenderSettings
from .audio_editing import render, waveform
from .pipeline import atomic_json

def main():
    request=json.loads(Path(sys.argv[1]).read_text());cancel=Event()
    signal.signal(signal.SIGTERM,lambda *_:cancel.set())
    try:
        if request['command']=='build':
            result=compile_plan(request['source'],request['events'],request.get('transcript'),request.get('vad'),RenderSettings(**request['settings']),request.get('excluded',[]))
            plan=result
            result={'plan':plan,'source_peaks':waveform(request['source']['path'])}
            previous=request.get('output')
            if previous and previous['plan_hash']==plan['hash'] and Path(previous['path']).exists():result['output_peaks']=waveform(previous['path'])
        else:
            result=render(request['plan'],request['directory'],request.get('transcript'),cancel,lambda p:print(json.dumps(p),flush=True),request['command']=='preview')
            result={'manifest':result,'output_peaks':waveform(result['path'])}
        atomic_json(request['result'],result)
    except Exception as exc:
        print(str(exc),file=sys.stderr);sys.exit(1)
if __name__=='__main__':main()
