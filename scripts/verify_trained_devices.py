"""Independently retain runtime mappings, DRM descriptors and trained encoder output."""
from pathlib import Path
import sys,json,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from auk_local.engine import Encoder
m=Encoder('hybrid');x=np.load('artifacts/trained-encoder/input.npy');y=m(torch.from_numpy(x)).numpy();ref=np.load('artifacts/trained-encoder/reference.npy')
fds={}
for fd in Path('/proc/self/fd').iterdir():
 try:
  target=os.readlink(fd)
  if '/dev/' in target:fds[target]=Path('/proc/self/fdinfo',fd.name).read_text()
 except OSError:pass
r=dict(relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),placements=m.placements,device_descriptors=fds,loaded_libraries=sorted({l.split()[-1] for l in Path('/proc/self/maps').read_text().splitlines() if '.so' in l}))
Path('artifacts/trained-encoder/hardware-evidence.json').write_text(json.dumps(r,indent=2)+'\n')
