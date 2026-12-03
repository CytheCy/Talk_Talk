"""Replaceable streaming VAD provider; imports inference dependencies only in worker."""
from pathlib import Path
from typing import Protocol
import os
from .pipeline import fingerprint

VERSION='6.2'
COMMIT='be95df9152c0d7618fa1edfeb296fc3dae32376f'
URL=f'https://raw.githubusercontent.com/snakers4/silero-vad/{COMMIT}/src/silero_vad/data/silero_vad.onnx'
SHA256='1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'

def model_path():
    return Path(os.environ.get('XDG_CACHE_HOME',str(Path.home()/'.cache')))/'auk-local/silero-vad/6.2/silero_vad.onnx'

def verify(path=None):
    path=Path(path or model_path())
    if not path.exists() or fingerprint(path)!=SHA256:raise ValueError('Missing/corrupt Silero model. Run scripts/setup_pauses.sh.')
    return path

class VoiceActivityProvider(Protocol):
    sample_rate: int
    window_samples: int
    def reset(self): ...
    def score(self,samples) -> float: ...

class SileroOnnx:
    sample_rate=16000
    window_samples=512
    def __init__(self,path=None):
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(verify(path)),sess_options=options,providers=['CPUExecutionProvider'])
        self.reset()
    def reset(self):
        import numpy as np
        self.state=np.zeros((2,1,128),dtype='float32');self.context=np.zeros((1,64),dtype='float32')
    def score(self,samples):
        import numpy as np
        if len(samples)!=512:raise ValueError('Silero requires 512 samples at 16 kHz')
        audio=np.concatenate((self.context,np.asarray(samples,dtype='float32')[None,:]),axis=1)
        out,self.state=self.session.run(None,{'input':audio,'state':self.state,'sr':np.array(16000,dtype='int64')})
        self.context=audio[:,-64:].copy()
        return float(out[0][0])


def analyze(path,source,provider,progress=lambda p:None,cancelled=lambda:False):
    import subprocess
    import tempfile
    import numpy as np
    import soundfile as sf
    from time import monotonic
    started=monotonic();frames=[];provider.reset()
    with tempfile.TemporaryDirectory(prefix='auk-vad-') as tmp:
        decoded=Path(tmp)/'analysis.wav'
        process=subprocess.Popen(['ffmpeg','-v','error','-y','-i',str(path),'-vn','-ac','1','-ar',str(provider.sample_rate),'-c:a','pcm_f32le',str(decoded)])
        try:
            while process.poll() is None:
                if cancelled():raise InterruptedError('Analysis cancelled')
                try:process.wait(timeout=.1)
                except subprocess.TimeoutExpired:pass
            if process.returncode:raise ValueError('Analysis decoding failed')
        finally:
            if process.poll() is None:process.kill();process.wait()
        with sf.SoundFile(decoded) as audio:
            offset=0
            for block in audio.blocks(blocksize=provider.window_samples,dtype='float32'):
                if cancelled():raise InterruptedError('Analysis cancelled')
                n=len(block);a=offset/provider.sample_rate;b=min(source['duration'],(offset+n)/provider.sample_rate)
                energy=float(np.sqrt(np.mean(block**2)))
                score=provider.score(np.pad(block,(0,provider.window_samples-n)))
                frames.append([a,b,score,energy]);offset+=n
                if len(frames)%100==0:progress(min(99,int(b/max(.001,source['duration'])*100)))
    if fingerprint(path)!=source['id']:raise ValueError('Source changed during VAD')
    progress(100)
    result=dict(version=1,source_id=source['id'],model='Silero VAD',model_version=VERSION,model_sha256=SHA256,
                device='CPUExecutionProvider',sample_rate=provider.sample_rate,frames=frames,processing_seconds=monotonic()-started)

    from .pauses import speech_intervals
    result['speech_intervals']=speech_intervals(result)
    return result
