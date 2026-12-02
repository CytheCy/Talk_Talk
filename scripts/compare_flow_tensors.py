"""Compare full tensor captures, retaining the first divergent trained stage."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--actual',type=Path,required=True);p.add_argument('--reference',type=Path,default=Path('artifacts/flow-parity/torch'));p.add_argument('--report',type=Path,required=True);a=p.parse_args();rows=[]
for name in ['time','text','audio','first_audio','first_text','double_audio','double_text','single','velocity']:
 ref=np.fromfile(a.reference/(name+'.f32'),dtype='<f4');actual=np.fromfile(a.actual/(name+'.f32'),dtype='<f4')
 if actual.shape!=ref.shape:raise RuntimeError(name+' shape mismatch')
 delta=actual.astype(np.float64)-ref;den=np.linalg.norm(ref.astype(np.float64));relative=float(np.linalg.norm(delta)/max(den,1e-30))
 rows.append(dict(stage=name,elements=ref.size,finite=bool(np.isfinite(actual).all()),relative_l2=relative,max_abs_error=float(abs(delta).max())))
a.report.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
