"""Build pinned audio.cpp against a project-local, signed Fedora Vulkan SDK."""
import hashlib,json,shutil,subprocess,urllib.request,sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];cache=ROOT/'cache/vulkan-rpms';cache.mkdir(parents=True,exist_ok=True);sdk=ROOT/'.local/vulkan-sdk';sdk.mkdir(parents=True,exist_ok=True)
def sha256(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
for row in json.loads((ROOT/'scripts/vulkan-sdk.lock.json').read_text()):
 p=cache/row['filename']
 if not p.exists() or sha256(p)!=row['sha256']:
  partial=p.with_suffix(p.suffix+'.part')
  urllib.request.urlretrieve(row['url'],partial)
  if sha256(partial)!=row['sha256']:raise RuntimeError('RPM integrity mismatch '+str(partial))
  partial.replace(p)
 subprocess.run(['rpmkeys','--checksig',str(p)],check=True)
 payload=subprocess.check_output(['rpm2cpio',str(p)]);subprocess.run(['cpio','-idmu','--quiet','--no-absolute-filenames'],input=payload,cwd=sdk,check=True)
patch=ROOT/'patches/audio-cpp-external-latents.patch';repo=ROOT/'upstream/audio.cpp'
if subprocess.run(['git','apply','--reverse','--check',str(patch)],cwd=repo,capture_output=True).returncode:
 subprocess.run(['git','apply','--check',str(patch)],cwd=repo,check=True);subprocess.run(['git','apply',str(patch)],cwd=repo,check=True)
cmake=shutil.which('cmake') or str(ROOT/'.venv/bin/cmake')
command=[cmake,'-S',str(repo),'-B',str(ROOT/'build/audio-vulkan'),'-DCMAKE_BUILD_TYPE=Release','-DENGINE_ENABLE_CUDA=OFF','-DENGINE_ENABLE_HIP=OFF','-DENGINE_ENABLE_VULKAN=ON','-DENGINE_ENABLE_SYCL=OFF','-DENGINE_ENABLE_METAL=OFF','-DAUDIOCPP_MODEL_SET=custom','-DAUDIOCPP_MODELS=auk','-DENGINE_BUILD_EXAMPLES=ON',f'-DVulkan_INCLUDE_DIR={sdk}/usr/include','-DVulkan_LIBRARY=/usr/lib64/libvulkan.so.1',f'-DVulkan_GLSLC_EXECUTABLE={sdk}/usr/bin/glslc']
subprocess.run(command,check=True);subprocess.run([cmake,'--build',str(ROOT/'build/audio-vulkan'),'--target','audiocpp_cli','-j2'],check=True)

from auk_local.native_build import record_build
record_build(ROOT)
