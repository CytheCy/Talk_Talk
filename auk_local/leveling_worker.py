"""Stage 6 subprocess boundary; cooperative cancellation and atomic JSON protocol."""
import json
from pathlib import Path
import signal
import sys
from threading import Event
from .pipeline import atomic_json
from .leveling import Settings, render, measure, regions
from .audio_editing import waveform

def main():
    request=json.loads(Path(sys.argv[1]).read_text());cancel=Event()
    signal.signal(signal.SIGTERM,lambda *_:cancel.set())
    try:
        s=Settings(**request['settings']).validate();source=request['source']
        if request['command']=='analyze':
            speech,_,_=regions(source,request.get('vad'))
            result=dict(analysis=measure(source['path'],speech,s.activity_threshold,cancel),source_peaks=waveform(source['path']))
            if request.get('output') and Path(request['output']['path']).exists():result['output_peaks']=waveform(request['output']['path'])
        else:
            manifest=render(source,request['directory'],s,request.get('vad'),cancel,lambda p:print(json.dumps(p),flush=True),request['command']=='preview')
            result=dict(manifest=manifest,source_peaks=waveform(source['path']),output_peaks=waveform(manifest['path']))
        atomic_json(request['result'],result)
    except Exception as exc:print(str(exc),file=sys.stderr);sys.exit(1)
if __name__=='__main__':main()
