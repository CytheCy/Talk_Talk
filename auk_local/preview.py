"""Bounded, temporary audition render; never writes source audio."""
import subprocess
import tempfile
from pathlib import Path
from .pipeline import Event, fingerprint


def render_preview(source, event, output, context=1.5):
    import numpy as np
    import soundfile as sf
    event.validate(source)
    output=Path(output)
    path=Path(source['path'])
    if output.resolve()==path.resolve() or output.exists() and output.samefile(path):
        raise ValueError('Preview must not overwrite source audio.')
    begin=max(0.,event.start-context)
    end=min(source['duration'],event.end+context)
    with tempfile.TemporaryDirectory(prefix='auk-preview-') as tmp:
        decoded=Path(tmp)/'context.wav'
        subprocess.run(['ffmpeg','-v','error','-y','-ss',str(begin),'-i',str(path),'-t',str(end-begin),'-c:a','pcm_f32le',str(decoded)],check=True)
        audio,rate=sf.read(decoded,always_2d=True,dtype='float32')
        a,b=round((event.start-begin)*rate),round((event.end-begin)*rate)
        a,b=max(0,a),min(len(audio),b)
        if event.action=='Remove':
            left,right=audio[:a],audio[b:]
            n=min(round(.005*rate),len(left),len(right))
            if n:
                ramp=np.linspace(0,1,n,dtype='float32')[:,None]
                audio=np.concatenate([left[:-n],left[-n:]*(1-ramp)+right[:n]*ramp,right[n:]])
            else:
                audio=np.concatenate([left,right])
        elif event.action in ('Silence','Reduce Volume'):
            gain=0. if event.action=='Silence' else 10**(event.gain_db/20)
            envelope=np.full(max(0,b-a),gain,dtype='float32')
            n=min(round(.005*rate),len(envelope)//2)
            if n:
                envelope[:n]=np.linspace(1,gain,n);envelope[-n:]=np.linspace(gain,1,n)
            audio[a:b]*=envelope[:,None]
        sf.write(output,audio,rate,subtype='PCM_16')
    if fingerprint(path)!=source['id']:
        output.unlink(missing_ok=True)
        raise ValueError('Source changed while rendering preview.')
    return str(output)
