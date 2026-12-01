#!/usr/bin/env python3
"""Download pinned original weights with SHA-256 verification from release metadata."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
SOURCES=[('tencent/AuK-Flash','575b92f0895f75180bf2cbd35f2e176c5732b8ed','AuK-Flash'),('Qwen/Qwen2.5-Omni-3B','f75b40e3da2003cdd6e1829b1f420ca70797c34e','Qwen2.5-Omni-3B')]

def main():
    for repo,rev,folder in SOURCES:
        metadata=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true'))
        for f in metadata['siblings']:
            name=f['rfilename']
            if not name.endswith(('.safetensors','.json','.yaml','.txt','.jinja')):continue
            dest=ROOT/'models'/folder/name;dest.parent.mkdir(parents=True,exist_ok=True)
            expected=f.get('lfs',{}).get('sha256')
            if not dest.exists():
                print('Downloading',repo,name,flush=True)
                partial=dest.with_suffix(dest.suffix+'.part')
                urllib.request.urlretrieve(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',partial)
                partial.rename(dest)
            if expected:
                actual=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()
                if actual != expected:raise RuntimeError(f'Checksum mismatch: {dest}')
                print('Verified',name,actual,flush=True)
        (ROOT/'models'/folder/'source.json').write_text(json.dumps(dict(repository=repo,revision=rev),indent=2)+'\n')

if __name__=='__main__':main()
