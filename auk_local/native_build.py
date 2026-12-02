"""Refuse a stale native binary when the reproducible source patch changes."""
import hashlib
import json
from pathlib import Path
import subprocess

SOURCE_REVISION='80b1a58248144d4ecb675452690be6e0d46df1a5'


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def manifest(binary,patch,spec):
    return dict(source_revision=SOURCE_REVISION,binary_sha256=digest(binary),patch_sha256=digest(patch),spec_sha256=digest(spec))


def verify(manifest_path,binary,patch,spec):
    try:record=json.loads(manifest_path.read_text())
    except (OSError,ValueError) as error:raise RuntimeError('Native build manifest missing; run scripts/setup_vulkan.py') from error
    if record!=manifest(binary,patch,spec):raise RuntimeError('Native binary or source patch changed; rebuild with scripts/setup_vulkan.py')
    return record


def record_build(root):
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root/'upstream/audio.cpp',text=True).strip()
    if actual!=SOURCE_REVISION:raise RuntimeError('Native source revision differs from the pinned release')
    subprocess.run(['git','apply','--reverse','--check',str(root/'patches/audio-cpp-external-latents.patch')],cwd=root/'upstream/audio.cpp',check=True)
    data=manifest(root/'build/audio-vulkan/bin/audiocpp_cli',root/'patches/audio-cpp-external-latents.patch',root/'config/auk-external-latents.json')
    path=root/'build/audio-vulkan/auk-local-build.json';partial=path.with_suffix('.json.part');partial.write_text(json.dumps(data,indent=2)+'\n');partial.replace(path)
    return data
