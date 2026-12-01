"""Create seeded CPU reference and real generator fixture for reproducible conversion."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import soundfile as sf,torch,torchaudio
from auk_local.engine import Engine,ROOT
p=ROOT/'artifacts/reference';p.mkdir(parents=True,exist_ok=True)
x,sr=sf.read(ROOT/'upstream/AuK/assets/demo-input-audio/se/se-zh-1-input.wav',dtype='float32',always_2d=True)
x=torch.from_numpy(x.mean(axis=1).copy())[None];x=torchaudio.functional.resample(x,sr,24000);x=torch.nn.functional.pad(x,(0,max(0,120000-x.shape[-1])))[:,:120000]
sf.write(p/'input-5s.wav',x.squeeze().numpy(),24000,subtype='FLOAT')
e=Engine('cpu',capture=True)
y,sr,r=e.edit(x,24000,"Remove background noise and preserve the original speaker's voice, spoken words, pronunciation, timing, and emotional delivery.",42)
sf.write(p/'cpu-bootstrap.wav',y.squeeze().numpy(),sr,subtype='FLOAT');(p/'cpu-bootstrap.json').write_text(json.dumps(r,indent=2)+'\n')
