"""Optional English aligner installation and explicitly offline local loading."""
import hashlib
import json
from pathlib import Path
import urllib.request
from .pipeline import atomic_json, fingerprint

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=json.loads((ROOT/'config/alignment-models.json').read_text())


def root():
    from .transcription_worker import cache_root
    return cache_root()/'alignment'


def verify():
    for key,meta in MANIFEST.items():
        for name,info in meta['files'].items():
            path=root()/key/name
            if not path.is_file() or path.stat().st_size!=info['size']:
                raise ValueError('Install English alignment models first.')
            if info['sha256']:
                valid=fingerprint(path)==info['sha256']
            else:
                data=path.read_bytes();valid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==info['git_sha1']
            if not valid:raise ValueError('Corrupt alignment artifact: '+name)


def install(emit):
    for key,meta in MANIFEST.items():
        directory=root()/key;directory.mkdir(parents=True,exist_ok=True)
        for name,info in meta['files'].items():
            path=directory/name
            if path.exists() and path.stat().st_size==info['size']:continue
            emit(message='Downloading alignment '+key+'/'+name)
            part=path.with_suffix('.part')
            try:
                with urllib.request.urlopen(f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{name}",timeout=120) as src,part.open('wb') as out:
                    while block:=src.read(1024*1024):out.write(block)
                part.replace(path)
            finally:part.unlink(missing_ok=True)
        atomic_json(directory/'provenance.json',{**meta,'sha256':{n:fingerprint(directory/n) for n in meta['files']}})
    verify()
    emit(message='English forced aligner installed and verified.')


def load():
    verify()
    from crisperwhisper import ForcedAligner
    from nyra_align import features
    import nyra_align.aligner
    # nyra-align 0.2.5 does not expose a WavLM path argument. Bind its loader
    # to the verified local path in this isolated worker to guarantee offline use.
    def load_local(model_name=None,device='cpu',dtype=None):
        return features.load_wavlm(str(root()/'wavlm'),device=device,dtype=dtype)
    nyra_align.aligner.load_wavlm=load_local
    return ForcedAligner(model=str(root()/'aligner'),device='cpu',precision='fp32',segment_gap=1.)
