import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,soundfile as sf
from auk_local.engine import Engine
x,sr=sf.read('artifacts/reference/input-5s.wav',dtype='float32',always_2d=True)
e=Engine(profile='hybrid',capture=True)
y,sr,report=e.edit(torch.from_numpy(x.T.copy()),sr,"Remove background noise and preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery.",42)
sf.write('artifacts/reference/hybrid-5s.wav',y.squeeze().numpy(),sr,subtype='FLOAT')
Path('artifacts/reference/hybrid-5s.json').write_text(json.dumps(report,indent=2)+'\n')
