"""Measure paired STOI/ESTOI and seam proxies without rerunning neural metrics."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from auk_local.quality import intelligibility,boundary_discontinuity
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clean',required=True);p.add_argument('--audio',nargs='+',required=True);p.add_argument('--report',required=True);a=p.parse_args()
def load(path):
 y,sr=sf.read(path,dtype='float32',always_2d=True);y=y.mean(1)
 if sr!=16000:factor=gcd(sr,16000);y=resample_poly(y,16000//factor,sr//factor)
 return y
clean=load(a.clean);rows=[]
for file in a.audio:
 y=load(file);count=min(len(y),len(clean));metrics=intelligibility(clean[:count],y[:count],16000)
 rows.append(dict(file=file,seconds=len(y)/16000,duration_error_seconds=(len(y)-len(clean))/16000,paired=metrics,boundaries=boundary_discontinuity(y,16000)))
Path(a.report).write_text(json.dumps(dict(results=rows,proxies_require_listening=True),indent=2)+'\n');print(json.dumps(rows,indent=2))
