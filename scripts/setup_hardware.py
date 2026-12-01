#!/usr/bin/env python3
"""Extract hash-pinned official Intel packages locally; never install system packages."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def extract_deb(package, target):
    members = subprocess.check_output(['ar', 't', str(package)], text=True).splitlines()
    member = next(m for m in members if m.startswith('data.tar.'))
    data = subprocess.check_output(['ar', 'p', str(package), member])
    if member.endswith('.zst'):
        data = subprocess.check_output(['zstd', '-dc'], input=data)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(target, filter='data')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=['npu', 'gpu','gpu-new'])
    args = parser.parse_args()
    cache = ROOT / 'cache/downloads'
    cache.mkdir(parents=True, exist_ok=True)
    target = ROOT / '.local' / args.device
    target.mkdir(parents=True, exist_ok=True)
    packages = json.loads((ROOT / 'scripts/hardware-packages.lock.json').read_text())[args.device]
    for package in packages:
        path = cache / package['url'].rsplit('/', 1)[1]
        if not path.exists():
            partial = path.with_suffix('.part')
            urllib.request.urlretrieve(package['url'], partial)
            partial.rename(path)
        if hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() != package['sha256']:
            raise RuntimeError(f'Integrity failure: {path}')
        if path.name.endswith('.deb'):
            extract_deb(path, target)
        else:
            with tarfile.open(path) as archive:
                compiler = next(m for m in archive if 'compiler' in m.name and m.name.endswith('.deb'))
                deb = cache / Path(compiler.name).name
                deb.write_bytes(archive.extractfile(compiler).read())
                extract_deb(deb, target)
    if args.device == 'npu':
        lib = target / 'usr/lib/x86_64-linux-gnu/libnpu_driver_compiler.so'
        symbols = subprocess.check_output(['nm', '-D', str(lib)], text=True)
        if ' T vclAllocatedExecutableCreate2' not in symbols:
            raise RuntimeError('Required compiler API missing')
    else:
        vendors = target / 'vendors'
        vendors.mkdir(exist_ok=True)
        lib = next(target.rglob('libigdrcl.so'))
        (vendors / 'intel.icd').write_text(str(lib) + '\n')
    print(f'Prepared {target}; use scripts/with-hardware.sh COMMAND ...')

if __name__ == '__main__':
    main()
