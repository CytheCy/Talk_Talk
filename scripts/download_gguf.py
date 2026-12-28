#!/usr/bin/env python3
"""Fetch the pinned GGUF combination and verify LFS hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import urllib.error
import urllib.request

repo = 'audio-cpp/AuK-Base-and-Flash-GGUF'
rev = '2814a16a49b822a5709e11a78cfd7c1662f19b61'
root = Path('models/AuK-GGUF')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(url, destination, expected):
    partial = destination.with_suffix(destination.suffix + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        # A complete partial file may have been interrupted before its final rename.
        complete = re.fullmatch(r'bytes \*/(\d+)', error.headers.get('Content-Range', ''))
        if error.code != 416 or not complete or int(complete.group(1)) != offset:
            raise
    else:
        with response:
            if response.status == 206:
                content_range = re.match(r'bytes (\d+)-\d+/\d+', response.headers.get('Content-Range', ''))
                if not content_range or int(content_range.group(1)) != offset:
                    raise RuntimeError(f'Unexpected range response for {destination}')
                mode = 'ab'
            elif response.status == 200:
                mode = 'wb'
            else:
                raise RuntimeError(f'Unexpected HTTP status {response.status} for {destination}')
            with partial.open(mode) as output:
                shutil.copyfileobj(response, output)
    if expected and sha256(partial) != expected:
        raise RuntimeError(f'Integrity mismatch {partial}; remove it and retry')
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['flash', 'base'], default='flash')
    parser.add_argument('--quality', choices=['compact', 'balanced', 'all'], default='compact')
    parser.add_argument('--qwen-bf16', action='store_true')
    args = parser.parse_args()
    metadata = json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true'))
    selected = {f'auk-{args.variant}-q8_0.gguf', 'qwen2.5-omni-3b-q8_0.gguf', 'auk-vae-f32.gguf',
                'config/auk-flash.yaml', 'config/auk-base.yaml', 'tokenizer/tokenizer.json',
                'tokenizer/tokenizer_config.json'}
    if args.quality in ('balanced', 'all'):
        selected.add(f'auk-{args.variant}-f16.gguf')
    if args.qwen_bf16 or args.quality == 'all':
        selected.add('qwen2.5-omni-3b-bf16.gguf')
    for entry in metadata['siblings']:
        name = entry['rfilename']
        if name not in selected:
            continue
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected = entry.get('lfs', {}).get('sha256')
        if not destination.exists():
            print('Downloading', name, flush=True)
            download(f'https://huggingface.co/{repo}/resolve/{rev}/{name}', destination, expected)
        if expected and sha256(destination) != expected:
            raise RuntimeError(f'Integrity mismatch {destination}')
        print('Verified', name, flush=True)
    (root / 'source.json').write_text(json.dumps(dict(repository=repo, revision=rev), indent=2) + '\n')


if __name__ == '__main__':
    main()
