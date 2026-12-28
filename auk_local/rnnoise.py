"""Optional CPU RNNoise denoising; explicitly separate from instruction-guided AuK."""
import ctypes
import hashlib
import json
from math import gcd
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .audio import open_source_audio
from .cancellation import check_cancel
ROOT=Path(__file__).resolve().parents[1]


class RNNoise:
    def __init__(self):
        prefix=ROOT/'.local/rnnoise';path=prefix/'lib/librnnoise.so'
        try:record=json.loads((prefix/'provenance.json').read_text());lock=json.loads((ROOT/'scripts/rnnoise.lock.json').read_text())
        except OSError as error:raise RuntimeError('Install the optional RNNoise processor with scripts/setup_rnnoise.py') from error
        with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=record['library_sha256'] or record['revision']!=lock['revision'] or record['model']!=lock['model']:raise RuntimeError('RNNoise library provenance mismatch; rebuild the optional processor')
        self.provenance=record;self.lib=ctypes.CDLL(str(path));self.lib.rnnoise_create.argtypes=[ctypes.c_void_p];self.lib.rnnoise_create.restype=ctypes.c_void_p
        self.lib.rnnoise_destroy.argtypes=[ctypes.c_void_p];self.lib.rnnoise_destroy.restype=None
        self.lib.rnnoise_get_frame_size.argtypes=[];self.lib.rnnoise_get_frame_size.restype=ctypes.c_int
        array=np.ctypeslib.ndpointer(dtype=np.float32,ndim=1,flags='C_CONTIGUOUS')
        self.lib.rnnoise_process_frame.argtypes=[ctypes.c_void_p,array,array];self.lib.rnnoise_process_frame.restype=ctypes.c_float
        if self.lib.rnnoise_get_frame_size()!=480:raise RuntimeError('Unverified RNNoise frame geometry')
        self.state=self.lib.rnnoise_create(None)
        if not self.state:raise MemoryError('RNNoise state allocation failed')
    def close(self):
        if self.state:self.lib.rnnoise_destroy(self.state);self.state=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def denoise(samples,sample_rate,*,strength=.4,progress=None,cancel=None):
    samples=np.asarray(samples,dtype=np.float32)
    if samples.ndim!=1 or not len(samples) or not np.isfinite(samples).all() or sample_rate<1000 or not 0<=strength<=1:raise ValueError('RNNoise needs finite nonempty mono audio and a valid sample rate')
    check_cancel(cancel);start=time.perf_counter();factor=gcd(sample_rate,48000)
    resampled=resample_poly(samples,48000//factor,sample_rate//factor) if sample_rate!=48000 else samples
    length=len(resampled);hop=480;delay=2*hop;frames=(length+hop-1)//hop+2
    inputs=np.zeros(frames*hop,np.float32);np.multiply(resampled,32768.,out=inputs[:length]);output=np.empty_like(inputs)
    vad=[]
    with RNNoise() as processor:
        provenance=processor.provenance
        for index in range(frames):
            check_cancel(cancel);block=slice(index*hop,(index+1)*hop)
            vad.append(float(processor.lib.rnnoise_process_frame(processor.state,output[block],inputs[block])))
            if progress is not None and ((index+1)%max(100,frames//100)==0 or index+1==frames):
                elapsed=time.perf_counter()-start;progress(dict(event='rnnoise_progress',completed_frames=index+1,total_frames=frames,elapsed_seconds=elapsed,estimated_remaining_seconds=elapsed/(index+1)*(frames-index-1),device='CPU',native_auk=False))
    # The pinned source delays one analysis window and one spectrum (20 ms).
    result=output[delay:delay+length];result/=32768.
    if sample_rate!=48000:result=resample_poly(result,sample_rate//factor,48000//factor)
    result=np.pad(result,(0,max(0,len(samples)-len(result))))[:len(samples)]
    result=(samples*(1-strength)+result*strength).astype(np.float32)
    if not np.isfinite(result).all():raise RuntimeError('RNNoise produced nonfinite audio')
    return result,dict(processor='RNNoise',wet_mix_strength=strength,native_auk=False,instruction_guided=False,devices={'rnnoise':'CPU'},source_revision=provenance['revision'],model_sha256=provenance['model']['sha256'],algorithm_delay_samples_48k=delay,delay_compensated=True,seconds=time.perf_counter()-start,vad_probability_mean=float(np.mean(vad)))


def denoise_file(input_path,output_path,*,strength=.4,progress=None,cancel=None):
    source=Path(input_path);destination=Path(output_path)
    if source.resolve()==destination.resolve():raise ValueError('Output must differ from input')
    import psutil
    with open_source_audio(source, cancel) as audio:
        sr = audio.samplerate
        estimate = audio.frames/sr*48000*8 + audio.frames*audio.channels*4
        if estimate>psutil.virtual_memory().available*.5:raise MemoryError('Insufficient memory for the selected recording; use a shorter input')
        samples = audio.read(dtype='float32', always_2d=True).mean(axis=1)
    result,report=denoise(samples,sr,strength=strength,progress=progress,cancel=cancel);check_cancel(cancel)
    destination.parent.mkdir(parents=True,exist_ok=True);temporary=destination.with_name(destination.stem+'.tmp'+destination.suffix)
    sf.write(temporary,result,sr);temporary.replace(destination)
    report.update(output=str(destination),sample_rate=sr,samples=len(result),quality_validated=False)
    metadata=Path(str(destination)+'.json');partial=metadata.with_suffix('.json.part');partial.write_text(json.dumps(report,indent=2)+'\n');partial.replace(metadata)
    return report
