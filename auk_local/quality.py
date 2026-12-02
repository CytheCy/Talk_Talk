"""Paired intelligibility and boundary-discontinuity proxies, not listening tests."""
import numpy as np
from pystoi import stoi


def intelligibility(clean,output,sample_rate):
    clean=np.asarray(clean);output=np.asarray(output)
    if clean.ndim!=1 or clean.shape!=output.shape or not np.isfinite(clean).all() or not np.isfinite(output).all():
        raise ValueError('Paired metrics require equal finite mono signals')
    if len(clean)<sample_rate*.5 or np.linalg.norm(clean)<1e-10:
        return dict(stoi=None,estoi=None,reason='insufficient active reference audio')
    return dict(stoi=float(stoi(clean,output,sample_rate,extended=False)),estoi=float(stoi(clean,output,sample_rate,extended=True)),assumption='sample-aligned clean reference')


def boundary_discontinuity(samples,sample_rate,window_seconds=5,overlap_seconds=.5):
    samples=np.asarray(samples);derivative=np.abs(np.diff(samples));step=window_seconds-overlap_seconds
    size=round(window_seconds*sample_rate);stride=round(step*sample_rate)
    count=max(0,(len(samples)-size+stride-1)//stride)
    indices=np.arange(1,count+1)*stride+round(overlap_seconds*sample_rate/2)
    indices=indices[(indices>0)&(indices<len(samples))]
    reference=float(np.percentile(derivative,99.9)) if len(derivative) else 0.
    differences=derivative[indices-1]
    return dict(seams=len(indices),max_adjacent_difference_at_seam=float(differences.max()) if len(indices) else None,global_adjacent_difference_p999=reference,seam_to_p999_ratio=float(differences.max()/max(reference,1e-12)) if len(indices) else None,scope='fixed-window overlap centers; screens discontinuities, does not certify inaudible boundaries')
