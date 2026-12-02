import argparse
import logging
import json
from pathlib import Path
import sys
from .cancellation import CancelledError

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(prog='auk-local')
    p.add_argument('--config',default=str(ROOT/'config/default.json'))
    sub=p.add_subparsers(dest='command',required=True)
    edit=sub.add_parser('edit')
    edit.add_argument('--input',required=True);edit.add_argument('--instruction',required=True);edit.add_argument('--output',required=True)
    edit.add_argument('--device',choices=['cpu','gpu','hybrid','cpu-reference','gpu-prioritized','npu-prioritized','balanced','lowest-memory'],default=None)
    edit.add_argument('--gpu-backend',choices=['openvino','vulkan'])
    edit.add_argument('--quality',choices=['reference','compact','balanced'])
    edit.add_argument('--component',action='append',default=[],metavar='NAME=DEVICE')
    edit.add_argument('--postprocess',choices=['none','original-phase'],default='none',help='Optional classical suppression using original phase; separate from native AuK')
    edit.add_argument('--suppression-strength',type=float,default=.8)
    edit.add_argument('--seed',type=int,default=None);edit.add_argument('--resume',action='store_true')
    benchmark=sub.add_parser('benchmark',help='Synthetic operator execution and timing; not AuK audio evaluation')
    benchmark.add_argument('--device',choices=['CPU','GPU','NPU'])
    benchmark.add_argument('--output',default=str(ROOT/'artifacts/benchmark.json'))
    denoise=sub.add_parser('denoise',help='Optional RNNoise CPU noise suppression, separate from AuK instruction editing')
    denoise.add_argument('--input',required=True);denoise.add_argument('--output',required=True)
    denoise.add_argument('--strength',type=float,default=.4,help='Denoised fraction mixed with original audio, from 0 to 1')
    audio_benchmark=sub.add_parser('benchmark-audio',help='Run trained AuK with whole-system telemetry; quality metrics are separate')
    audio_benchmark.add_argument('--input',required=True)
    audio_benchmark.add_argument('--instruction',default='Remove background noise and preserve the original voice, words, pronunciation, timing, and emotional delivery.')
    audio_benchmark.add_argument('--devices',nargs='+',choices=['cpu','gpu','hybrid','npu-prioritized','lowest-memory'],default=['cpu','gpu','hybrid'])
    audio_benchmark.add_argument('--gpu-backend',choices=['openvino','vulkan'])
    audio_benchmark.add_argument('--quality',choices=['reference','compact','balanced'])
    audio_benchmark.add_argument('--output-dir',required=True)
    audio_benchmark.add_argument('--seed',type=int,default=42)
    sub.add_parser('diagnose')
    download=sub.add_parser('download-models')
    download.add_argument('--format',choices=['original','gguf','all'],default='original')
    download.add_argument('--quality',choices=['compact','balanced'],default='balanced')
    verify=sub.add_parser('verify-models',help='Offline checks against pinned official release hashes')
    verify.add_argument('--format',choices=['original','gguf','all'],default='all')
    verify.add_argument('--quality',choices=['compact','balanced'],default='balanced')
    verify.add_argument('--quick',action='store_true',help='Check sizes only; does not verify payload hashes')
    args=p.parse_args()
    if args.command=='edit' and not 0<=args.suppression_strength<=1:p.error('Suppression strength must be between zero and one')
    for handler in logging.getLogger().handlers:
        if isinstance(handler,logging.StreamHandler):handler.setStream(sys.stderr)
    if args.command=='denoise':
        from .rnnoise import denoise_file
        report=denoise_file(args.input,args.output,strength=args.strength,progress=lambda event:print(json.dumps(event),file=sys.stderr,flush=True))
        print(json.dumps(report));return 0
    if args.command=='diagnose':
        import subprocess
        return subprocess.call([sys.executable,str(ROOT/'scripts/probe_runtime.py'),'--output',str(ROOT/'artifacts/current-diagnostics.json')])
    if args.command=='benchmark':
        import subprocess
        command=[sys.executable,str(ROOT/'scripts/capability_suite.py'),'--output',args.output]+(['--device',args.device] if args.device else [])
        code=subprocess.call(command,stdout=sys.stderr)
        print(json.dumps(dict(report=args.output,kind='synthetic_operator_capabilities',exit_code=code)))
        return code
    if args.command=='benchmark-audio':
        from .benchmark import benchmark_audio
        print(json.dumps(benchmark_audio(ROOT,args.input,args.instruction,args.devices,args.output_dir,args.gpu_backend,args.quality,args.seed,args.config)))
        return 0
    if args.command=='verify-models':
        from .models import verify_models
        report=verify_models(args.format,args.quality,not args.quick);print(json.dumps(report));return 0 if report['passed'] else 1
    if args.command=='download-models':
        import subprocess
        commands=[]
        if args.format in ['original','all']:commands.append([sys.executable,str(ROOT/'scripts/download_models.py')])
        if args.format in ['gguf','all']:commands.append([sys.executable,str(ROOT/'scripts/download_gguf.py'),'--quality',args.quality])
        for command in commands:
            code=subprocess.call(command,cwd=ROOT,stdout=sys.stderr)
            if code:return code
        from .models import verify_models
        report=verify_models(args.format,args.quality);print(json.dumps(report));return 0 if report['passed'] else 1
    configuration=json.loads(Path(args.config).read_text())
    from .configuration import resolve_selection
    selection=resolve_selection(configuration,device=args.device,gpu_backend=args.gpu_backend,quality=args.quality,seed=args.seed)
    for name,value in selection.items():setattr(args,name,value)
    assignments=dict(configuration.get('components',{}))
    for assignment in args.component:
        name,device=assignment.split('=',1);assignments[name]=device.upper()
    from .editor import EditOptions,edit_file
    options=EditOptions(device=args.device,gpu_backend=args.gpu_backend,quality=args.quality,components=assignments,seed=args.seed,resume=args.resume,postprocess=args.postprocess,suppression_strength=args.suppression_strength)
    report=edit_file(args.input,args.instruction,args.output,options,progress=lambda event:print(json.dumps(event),file=sys.stderr,flush=True))
    print(json.dumps(report))
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (KeyboardInterrupt,CancelledError):
        print(json.dumps(dict(error='cancelled',resume=True)),file=sys.stderr);raise SystemExit(130)
    except Exception as error:
        print(json.dumps(dict(error=str(error),type=type(error).__name__)),file=sys.stderr);raise SystemExit(1)
