"""Isolated pause analysis and bounded audition JSON-lines API."""
import json
from pathlib import Path
import sys
import signal
import urllib.request
from .pipeline import atomic_json, audio_info, Event, fingerprint
from .vad import model_path, verify, URL, SHA256, SileroOnnx, analyze

def emit(**data):print(json.dumps(data),flush=True)

def install():
    target=model_path();target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists() or fingerprint(target)!=SHA256:
        part=target.with_suffix('.part')
        try:
            with urllib.request.urlopen(URL,timeout=60) as response,part.open('wb') as out:
                while block:=response.read(1024*1024):out.write(block)
            if fingerprint(part)!=SHA256:raise ValueError('Silero integrity check failed')
            part.replace(target)
        finally:part.unlink(missing_ok=True)
    verify();emit(message='Silero 6.2 verified. Offline CPU inference ready.')

def main():
    command=sys.argv[1]
    if command=='install':install();return
    if command=='inspect':
        from .detection_worker import run
        run('inspect',sys.argv[2],sys.argv[3]);return
    if command=='rules':
        from .pauses import PauseSettings,detect
        from dataclasses import asdict
        request=json.loads(Path(sys.argv[2]).read_text())
        result=detect(request['vad'],request['source'],PauseSettings(**request['settings']),request['transcript'],request['upstream'],[Event(**e) for e in request['previous']])
        atomic_json(sys.argv[3],dict(source_id=request['source']['id'],events=[asdict(e) for e in result],signature=request['signature']))
        return
    if command=='preview':
        from .pause_preview import render
        request=json.loads(Path(sys.argv[2]).read_text());render(request,request.get('output',sys.argv[3]));return
    source=audio_info(sys.argv[2])
    result=analyze(source['path'],source,SileroOnnx(),lambda p:emit(progress=p,message='Analyzing speech activity…'))
    import resource
    result['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    result['runtime_version']=__import__('onnxruntime').__version__
    atomic_json(sys.argv[3],result)
    emit(message=f"Speech activity cached in {result['processing_seconds']:.2f} s",progress=100)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:main()
    except KeyboardInterrupt:emit(message='Cancelled; previous results retained.');sys.exit(130)
    except Exception as exc:emit(error=str(exc));sys.exit(1)
