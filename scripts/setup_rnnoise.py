"""Build the optional official RNNoise CPU denoiser entirely inside this project."""
import hashlib,json,subprocess,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];lock=json.loads((ROOT/'scripts/rnnoise.lock.json').read_text());source=ROOT/'upstream/rnnoise';source.mkdir(parents=True,exist_ok=True)
for kind in ['source','model']:
 row=lock[kind];archive=ROOT/'cache'/row['filename'];archive.parent.mkdir(exist_ok=True)
 if not archive.exists():urllib.request.urlretrieve(row['url'],archive)
 if hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()!=row['sha256']:raise RuntimeError('RNNoise archive integrity mismatch: '+kind)
 with tarfile.open(archive) as tar:
  if kind=='model':tar.extractall(source,filter='data')
  else:
   for item in tar.getmembers():
    parts=Path(item.name).parts
    if len(parts)<2:continue
    item.name=str(Path(*parts[1:]));tar.extract(item,source,filter='data')
if (source/'model_version').read_text().strip()!=lock['model']['sha256']:raise RuntimeError('Source and trained model versions disagree')
prefix=ROOT/'.local/rnnoise';build=ROOT/'build/rnnoise'
subprocess.run(['cmake','-S',str(ROOT/'native/rnnoise'),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DRNNOISE_SOURCE_DIR='+str(source),'-DCMAKE_INSTALL_PREFIX='+str(prefix)],check=True)
subprocess.run(['cmake','--build',str(build),'-j','2'],check=True);subprocess.run(['cmake','--install',str(build)],check=True)
lock['library_sha256']=hashlib.file_digest((prefix/'lib/librnnoise.so').open('rb'),'sha256').hexdigest();(prefix/'provenance.json').write_text(json.dumps(lock,indent=2)+'\n')
(ROOT/'artifacts/rnnoise-build.json').write_text(json.dumps(lock,indent=2)+'\n')
print('Installed optional RNNoise CPU library into',prefix)
