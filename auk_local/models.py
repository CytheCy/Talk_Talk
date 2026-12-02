"""Offline integrity verification against pinned official release metadata."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RELEASES=[
 ('AuK-Flash','tencent--AuK-Flash.json','575b92f0895f75180bf2cbd35f2e176c5732b8ed'),
 ('Qwen2.5-Omni-3B','Qwen--Qwen2.5-Omni-3B.json','f75b40e3da2003cdd6e1829b1f420ca70797c34e'),
 ('AuK-GGUF','audio-cpp--AuK-Base-and-Flash-GGUF.json','2814a16a49b822a5709e11a78cfd7c1662f19b61'),
]


def release_files(format='all',quality='balanced',root=ROOT):
    for folder,metadata,revision in RELEASES:
        if format=='original' and folder=='AuK-GGUF' or format=='gguf' and folder!='AuK-GGUF':continue
        data=json.loads((root/'artifacts/model-metadata'/metadata).read_text())
        if data['sha']!=revision:raise RuntimeError('Pinned release metadata revision mismatch')
        selected={'auk-flash-f16.gguf' if quality=='balanced' else 'auk-flash-q8_0.gguf','qwen2.5-omni-3b-q8_0.gguf','auk-vae-f32.gguf','config/auk-flash.yaml','config/auk-base.yaml','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json'}
        for row in data['siblings']:
            name=row['rfilename']
            if folder=='AuK-GGUF' and name not in selected:continue
            if folder!='AuK-GGUF' and not name.endswith(('.safetensors','.json','.yaml','.txt','.jinja')):continue
            path=Path(folder)/name
            if path.is_absolute() or '..' in path.parts:raise RuntimeError('Unsafe model manifest filename')
            yield path,row


def verify_file(path,metadata,full=True):
    if not path.is_file():return dict(status='missing',passed=False)
    size=path.stat().st_size
    if size!=metadata['size']:return dict(status='size_mismatch',passed=False,size=size,expected_size=metadata['size'])
    if not full:return dict(status='size_checked_only',passed=True,size=size,hash_verified=False)
    expected=metadata.get('lfs',{}).get('sha256')
    with path.open('rb') as stream:
        if expected:
            actual=hashlib.file_digest(stream,'sha256').hexdigest();algorithm='sha256'
        else:
            expected=metadata['blobId'];digest=hashlib.sha1();digest.update(f'blob {size}\0'.encode())
            while block:=stream.read(1024*1024):digest.update(block)
            actual=digest.hexdigest();algorithm='git_blob_sha1'
    return dict(status='verified' if actual==expected else 'hash_mismatch',passed=actual==expected,size=size,hash_verified=actual==expected,algorithm=algorithm,expected=expected,actual=actual)


def verify_models(format='all',quality='balanced',full=True,root=ROOT):
    rows=[dict(file=str(path),**verify_file(root/'models'/path,metadata,full)) for path,metadata in release_files(format,quality,root)]
    return dict(format=format,quality=quality,full_hash_verification=full,passed=bool(rows) and all(r['passed'] for r in rows),files=rows)


def stat_signature(backend,quality,profile,root=ROOT):
    """Invalidate inference recovery when model or converted graph files change."""
    format='all' if backend=='vulkan' and profile not in ['cpu','cpu-reference','lowest-memory'] else 'original'
    paths=[root/'models'/path for path,_ in release_files(format,quality,root)]
    if profile not in ['cpu','cpu-reference','lowest-memory']:
        paths += list((root/'artifacts/trained-encoder').glob('*.xml'))+list((root/'artifacts/trained-encoder').glob('*.bin'))
        if backend=='openvino':paths+=list((root/'artifacts/generator-blocks').glob('block-*.*'))
    rows=[]
    for path in sorted(set(paths)):
        info=path.stat() if path.exists() else None
        rows.append((str(path.relative_to(root)),(info.st_size,info.st_mtime_ns) if info else None))
    return json.dumps(rows,separators=(',',':')).encode()
