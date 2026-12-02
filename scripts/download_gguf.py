"""Fetch the pinned smallest published GGUF combination and verify LFS hashes."""
import argparse,json,hashlib,urllib.request
from pathlib import Path
repo='audio-cpp/AuK-Base-and-Flash-GGUF';rev='2814a16a49b822a5709e11a78cfd7c1662f19b61';root=Path('models/AuK-GGUF')
metadata=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true'))
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--variant',choices=['flash','base'],default='flash');parser.add_argument('--quality',choices=['compact','balanced','all'],default='compact');parser.add_argument('--qwen-bf16',action='store_true');args=parser.parse_args()
selected={f'auk-{args.variant}-q8_0.gguf','qwen2.5-omni-3b-q8_0.gguf','auk-vae-f32.gguf','config/auk-flash.yaml','config/auk-base.yaml','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json'}
if args.quality in ['balanced','all']:selected.add(f'auk-{args.variant}-f16.gguf')
if args.qwen_bf16 or args.quality=='all':selected.add('qwen2.5-omni-3b-bf16.gguf')
for f in metadata['siblings']:
 name=f['rfilename']
 if name not in selected:continue
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  print('Downloading',name,flush=True);part=p.with_suffix(p.suffix+'.part');urllib.request.urlretrieve(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',part);part.rename(p)
 expected=f.get('lfs',{}).get('sha256')
 if expected and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()!=expected:raise RuntimeError('Integrity mismatch '+name)
 print('Verified',name,flush=True)
(root/'source.json').write_text(json.dumps(dict(repository=repo,revision=rev),indent=2)+'\n')
