"""Build a tensor probe against the pinned, existing native Vulkan runtime."""
import argparse,json,shlex,subprocess
p=argparse.ArgumentParser();p.add_argument("--probe",choices=["flow","gather","broadcast"],default="flow");probe=p.parse_args().probe+"_probe"
from pathlib import Path
root=Path(__file__).resolve().parents[1];build=root/'build/audio-vulkan'
flags={}
for line in (build/'CMakeFiles/engine_runtime.dir/flags.make').read_text().splitlines():
 if ' = ' in line:
  key,value=line.split(' = ',1);flags[key]=shlex.split(value)
args=['/usr/bin/c++']+flags['CXX_DEFINES']+flags['CXX_INCLUDES']+flags['CXX_FLAGS']+['-c',str(root/('native/'+probe+'.cpp')),'-o',str(build/(probe+'.o'))]
subprocess.run(args,cwd=build,check=True)
link=shlex.split((build/'CMakeFiles/audiocpp_cli.dir/link.txt').read_text());objects=[x for x in link if x.endswith('.o')];link=[x for x in link if x not in objects];link.insert(1,str(build/(probe+'.o')));link[link.index('-o')+1]=str(build/('bin/'+probe));subprocess.run(link,cwd=build,check=True)
