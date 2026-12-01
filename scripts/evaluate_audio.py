"""Basic signal checks; these do not establish intelligibility or speaker identity."""
import argparse,json
from pathlib import Path
import numpy as np,soundfile as sf
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--report',required=True);a=p.parse_args()
x,sx=sf.read(a.input,dtype='float32');y,sy=sf.read(a.output,dtype='float32')
r=dict(input=a.input,output=a.output,sample_rates=[sx,sy],durations=[len(x)/sx,len(y)/sy],finite=bool(np.isfinite(y).all()),input_rms=float(np.sqrt((x*x).mean())),output_rms=float(np.sqrt((y*y).mean())),peak=float(abs(y).max()),clipped_fraction=float((abs(y)>=1).mean()),word_preservation=None,speaker_identity=None,noise_reduction=None,subjective_review_required=True)
if sx==sy and x.shape==y.shape:
 r['waveform_rmse']=float(np.sqrt(((x-y)**2).mean()))
Path(a.report).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
