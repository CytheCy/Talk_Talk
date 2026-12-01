import argparse
import contextlib
import logging
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
import torch
from .audio import windows,stitch
from .engine import Engine,ROOT

def main():
    p=argparse.ArgumentParser(prog='auk-local')
    sub=p.add_subparsers(dest='command',required=True)
    edit=sub.add_parser('edit')
    edit.add_argument('--input',required=True);edit.add_argument('--instruction',required=True);edit.add_argument('--output',required=True)
    edit.add_argument('--device',choices=['cpu','gpu','hybrid'],default='hybrid')
    edit.add_argument('--seed',type=int,default=42);edit.add_argument('--resume',action='store_true')
    sub.add_parser('diagnose');sub.add_parser('download-models')
    args=p.parse_args()
    for handler in logging.getLogger().handlers:
        if isinstance(handler,logging.StreamHandler):handler.setStream(sys.stderr)
    if args.command=='diagnose':
        import subprocess
        return subprocess.call([sys.executable,str(ROOT/'scripts/probe_runtime.py'),'--output',str(ROOT/'artifacts/current-diagnostics.json')])
    if args.command=='download-models':
        import subprocess
        return subprocess.call([sys.executable,str(ROOT/'scripts/download_models.py')])
    source=Path(args.input);destination=Path(args.output)
    if source.resolve()==destination.resolve():p.error('Output must differ from input')
    x,sr=sf.read(source,dtype='float32',always_2d=True);x=x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all():p.error('Input must contain finite audio samples')
    source_sr=sr;original_length=len(x)
    if sr!=24000:
        import torchaudio
        x=torchaudio.functional.resample(torch.from_numpy(x),sr,24000).numpy();sr=24000
    key=hashlib.sha256(source.read_bytes()+json.dumps(dict(instruction=args.instruction,device=args.device,seed=args.seed,revision='575b92f0895f75180bf2cbd35f2e176c5732b8ed',format=1),sort_keys=True).encode()).hexdigest()
    cache=destination.with_name(destination.name+'.work')/key;cache.mkdir(parents=True,exist_ok=True)
    engine=None;chunks=[];reports=[];start_time=time.perf_counter()
    spans=list(windows(len(x),120000,12000))
    for index,(start,end) in enumerate(spans):
        path=cache/f'{index:06}.wav';metadata=cache/f'{index:06}.json'
        if args.resume and path.exists() and metadata.exists():
            y,_=sf.read(path,dtype='float32');report=json.loads(metadata.read_text())
        else:
            if engine is None:
                with contextlib.redirect_stdout(sys.stderr):engine=Engine(args.device)
            block=np.pad(x[start:end],(0,120000-(end-start)))
            with contextlib.redirect_stdout(sys.stderr):
                y,out_sr,report=engine.edit(torch.from_numpy(block[None]),sr,args.instruction,args.seed+index)
            if out_sr!=sr:raise RuntimeError('Unexpected model sample rate')
            y=y.squeeze().detach().numpy()[:end-start]
            if len(y)!=end-start or not np.isfinite(y).all():raise RuntimeError('Invalid generated chunk')
            temporary=path.with_suffix('.tmp.wav');sf.write(temporary,y,sr,subtype='FLOAT');temporary.replace(path)
            metadata.write_text(json.dumps(report,indent=2)+'\n')
        chunks.append((start,y));reports.append(report)
        print(json.dumps(dict(event='progress',completed=index+1,total=len(spans),elapsed_seconds=time.perf_counter()-start_time,devices=report['devices'])),file=sys.stderr,flush=True)
    output=stitch(chunks,len(x),12000)
    if source_sr!=sr:
        import torchaudio
        output=torchaudio.functional.resample(torch.from_numpy(output),sr,source_sr).numpy()
    output=np.pad(output,(0,max(0,original_length-len(output))))[:original_length]
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.stem+'.tmp'+destination.suffix)
    sf.write(temporary,output,source_sr);temporary.replace(destination)
    report=dict(output=str(destination),sample_rate=source_sr,samples=len(output),profile=args.device,seed=args.seed,chunks=reports,total_seconds=time.perf_counter()-start_time,quality_validated=False)
    Path(str(destination)+'.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:
        print(json.dumps(dict(error='cancelled',resume=True)),file=sys.stderr);raise SystemExit(130)
    except Exception as error:
        print(json.dumps(dict(error=str(error),type=type(error).__name__)),file=sys.stderr);raise SystemExit(1)
