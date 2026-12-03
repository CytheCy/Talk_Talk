"""Bounded context preview with interior cuts and duration-neutral edge fades."""
from pathlib import Path
import subprocess
import tempfile
from .pipeline import Event, fingerprint
from .pauses import union


def render(request,output):
    import numpy as np
    import soundfile as sf
    source=request['source'];path=Path(source['path']);output=Path(output)
    if output.resolve()==path.resolve() or output.exists() and output.samefile(path):raise ValueError('Preview cannot overwrite source')
    events=[Event(**e) for e in request['events']]
    if not events:raise ValueError('Select pauses first')
    for e in events:e.validate(source)
    begin=max(0,min(e.start for e in events)-1.5);end=min(source['duration'],max(e.end for e in events)+1.5)
    if end-begin>180:raise ValueError('Select consecutive pauses within a three-minute context for bounded preview')
    cuts=union([i for e in events for i in e.removal_intervals]) if request.get('shortened',True) else []
    if request.get('upstream') and request.get('shortened',True):
        from .pauses import approved
        cuts=union(cuts+[[max(begin,e['start']),min(end,e['end'])] for e in approved(request['upstream']) if begin<e['end'] and e['start']<end])
    with tempfile.TemporaryDirectory(prefix='auk-pause-preview-') as tmp:
        decoded=Path(tmp)/'context.wav'
        subprocess.run(['ffmpeg','-v','error','-y','-ss',str(begin),'-i',str(path),'-t',str(end-begin),'-c:a','pcm_f32le',str(decoded)],check=True)
        audio,rate=sf.read(decoded,dtype='float32',always_2d=True)
        # Separate 3 ms fades retain exact cut duration; there is no hidden overlap.
        for a,b in reversed(cuts):
            a=max(0,round((a-begin)*rate));b=min(len(audio),round((b-begin)*rate))
            if b<=a:continue
            n=min(round(.003*rate),a,len(audio)-b)
            if n:
                audio[a-n:a]*=np.linspace(1,0,n)[:,None]
                audio[b:b+n]*=np.linspace(0,1,n)[:,None]
            audio=np.concatenate((audio[:a],audio[b:]))
        sf.write(output,audio,rate,subtype='PCM_16',format='WAV')
    if fingerprint(path)!=source['id']:
        output.unlink(missing_ok=True);raise ValueError('Source changed during preview')
    return {'duration':len(audio)/rate,'removed_duration':sum(b-a for a,b in cuts),'fade_overlap':0}
