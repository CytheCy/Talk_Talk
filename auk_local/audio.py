"""Deterministic fixed-duration windows and normalized overlap-add."""
import numpy as np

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
