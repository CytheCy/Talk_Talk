"""Optional classical spectral masking using AuK output and original audio phase."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import stft, istft
from .audio import windows, stitch


def original_phase(source, edited, sample_rate, strength=.8):
    """Use the generated magnitude as a suppression estimate on original audio.

    This is complementary processing, not native AuK output. It cannot insert new
    speech, shift words in time, or increase any original time-frequency bin.
    Ten-second overlapping blocks bound temporary allocations on long recordings.
    """
    source=np.asarray(source,dtype=np.float32);edited=np.asarray(edited,dtype=np.float32)
    if source.ndim!=1 or source.shape!=edited.shape or not len(source):
        raise ValueError('Postprocessing needs equal nonempty mono waveforms')
    if sample_rate<1000 or not 0<=strength<=1 or not np.isfinite(source).all() or not np.isfinite(edited).all():
        raise ValueError('Invalid postprocessing samples, rate, or strength')
    if strength==0:return source.copy()
    size=1024;hop=256;chunks=[]
    for start,end in windows(len(source),10*sample_rate,2*size):
        x=source[start:end];y=edited[start:end];length=len(x)
        x=np.pad(x,(0,max(0,size-length)));y=np.pad(y,(0,max(0,size-length)))
        _,_,a=stft(x,fs=sample_rate,nperseg=size,noverlap=size-hop)
        _,_,b=stft(y,fs=sample_rate,nperseg=size,noverlap=size-hop)
        input_magnitude=np.abs(a);output_magnitude=np.abs(b)
        # Match a robust speech-energy scale before estimating attenuation.
        input_energy=np.sqrt(np.mean(input_magnitude**2,axis=0));output_energy=np.sqrt(np.mean(output_magnitude**2,axis=0))
        active=input_energy>=np.percentile(input_energy,65)
        scale=float(np.linalg.norm(input_energy[active])/max(np.linalg.norm(output_energy[active]),1e-12))
        gain=np.zeros_like(input_magnitude) if not np.any(output_magnitude) else np.divide(
            output_magnitude*scale,input_magnitude,out=np.ones_like(input_magnitude),where=input_magnitude>1e-20)
        gain=np.minimum(1.,gain)
        gain=gaussian_filter(gain,sigma=(1.,2.))
        gain=(1-strength)+strength*np.clip(gain,0,1)
        _,result=istft(a*gain,fs=sample_rate,nperseg=size,noverlap=size-hop)
        chunks.append((start,result[:length].astype(np.float32)))
    return stitch(chunks,len(source),2*size)
