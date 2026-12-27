"""Source audio decoding, deterministic windows and normalized overlap-add."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf


@contextmanager
def open_source_audio(path, cancel=None):
    """Open recording samples at their native rate, decoding M4A for libsndfile."""
    path = Path(path)
    with ExitStack() as stack:
        if path.suffix.lower() == '.m4a':
            from .leveling import run as run_ffmpeg
            from .pipeline import audio_metadata
            path = path.resolve(strict=True)
            metadata = audio_metadata(path)
            # Some AAC decoders return padding through the end of the last packet.
            frames = round(metadata['duration'] * metadata['sample_rate'])
            trim = ['-af', f'atrim=end_sample={frames}'] if frames > 0 else []
            directory = stack.enter_context(tempfile.TemporaryDirectory(prefix='auk-source-'))
            decoded = Path(directory) / 'decoded.wav'
            run_ffmpeg(['-v', 'error', '-i', path, '-map', '0:a:0', *trim,
                        '-c:a', 'pcm_f32le', '-rf64', 'auto', decoded], cancel)
            path = decoded
        with sf.SoundFile(path) as audio:
            yield audio


def windows(length,size,overlap):
    if length<1 or size<1 or not 0<=overlap<size:raise ValueError('Invalid window geometry')
    start=0
    while True:
        end=min(start+size,length)
        yield start,end
        if end==length:break
        start+=size-overlap

def stitch(chunks,length,overlap):
    output=np.zeros(length,np.float64);weights=np.zeros(length,np.float64)
    for start,samples in chunks:
        end=min(start+len(samples),length);samples=np.asarray(samples)[:end-start]
        w=np.ones(len(samples),np.float64)
        n=min(overlap,len(samples))
        if start>0:w[:n]*=np.linspace(0,1,n,endpoint=False)
        if end<length:w[-n:]*=np.linspace(1,0,n,endpoint=False)
        output[start:end]+=samples*w;weights[start:end]+=w
    if np.any(weights<=0):raise ValueError('Missing chunk coverage')
    return (output/weights).astype(np.float32)
