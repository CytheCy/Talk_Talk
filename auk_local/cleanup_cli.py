"""Headless seven-stage application entry point. JSON stdout, useful exit codes."""
import argparse
import json
from pathlib import Path
import signal
import sys
from threading import Event
from .pipeline import Pipeline,audio_info,atomic_json
from .cancellation import CancelledError
from .automation import Orchestrator,project_lock
from .exporting import capabilities,ExportSettings,BUILTINS,export_project,export_standalone,summary,validate_output,ReviewRequired,select_source

def main(argv=None):
    parser=argparse.ArgumentParser(prog='audio-cleanup')
    parser.add_argument('command',choices=['capabilities','create','status','run','stage','export','validate','report'])
    parser.add_argument('--project',default='cleanup-project.json');parser.add_argument('--input');parser.add_argument('--config');parser.add_argument('--stage',choices=['noise','unwanted','fillers','pauses','editing','leveling','export'])
    parser.add_argument('--mode',choices=['manual','assisted','automatic']);parser.add_argument('--resume',action='store_true');parser.add_argument('--output-dir');parser.add_argument('--filename');parser.add_argument('--export-preset',default='Video Narration');parser.add_argument('--preset',choices=['natural-narration','balanced-narration']);parser.add_argument('--source',choices=['original','denoised','edited','leveled'],default='leveled');parser.add_argument('--confirm-warnings',action='store_true');parser.add_argument('--output');parser.add_argument('--file');parser.add_argument('--request');parser.add_argument('--standalone',action='store_true')
    from .leveling import METHODS
    parser.add_argument('--leveling-method',choices=METHODS+('Automatic Selection',))
    parser.add_argument('--authorize-leveling',action='append',choices=METHODS,default=[])
    args=parser.parse_args(argv);cancel=Event();signal.signal(signal.SIGTERM,lambda *_:cancel.set());signal.signal(signal.SIGINT,lambda *_:cancel.set())
    try:
        if args.command=='stage' and not args.stage:raise ValueError('--stage is required for the stage command')
        config=json.loads(Path(args.config).read_text()) if args.config else {}
        if args.command=='capabilities':result=dict(formats=capabilities(),environments={name:(Path(__file__).resolve().parents[1]/name/'bin/python').exists() for name in ('.venv','.venv-detection','.venv-transcription','.venv-pauses')})
        else:
            p=Pipeline(args.project)
            if args.input:
                with project_lock(p):p.original(audio_info(args.input))
            if args.preset:
                from .leveling import PRESETS
                p.data['leveling_settings']=PRESETS[args.preset.replace('-',' ').title()];p.save()
            if args.leveling_method:
                from .leveling import Settings
                values={**p.data.get('leveling_settings',{}),'method':args.leveling_method,'authorized_methods':args.authorize_leveling}
                Settings(**values).validate()
                with project_lock(p):p.data['leveling_settings']=values;p.save()
            if args.command=='create':
                with project_lock(p):p.save()
            if args.command in ('create','status'):result=p.data
            elif args.command=='report':
                result=summary(p)
                if args.output:atomic_json(args.output,result)
            elif args.command=='validate':
                source=select_source(p,args.source);s=ExportSettings(**p.data.get('export_settings',BUILTINS[args.export_preset]));result=validate_output(args.file,source,s,cancel,source.get('speech_regions',()))
            elif args.command=='export':
                request=json.loads(Path(args.request).read_text()) if args.request else {}
                settings=request.get('settings',config.get('export_settings',[BUILTINS[args.export_preset]]))
                if args.standalone or request.get('standalone'):
                    if len(settings)!=1:raise ValueError('Standalone export accepts one audio format')
                    with project_lock(p):result=export_standalone(p,request.get('destination',args.output_dir or '.'),request.get('name',args.filename or 'recording'),ExportSettings(**settings[0]),request.get('source',args.source),request.get('confirm',args.confirm_warnings),request.get('collision',config.get('collision','cancel')),cancel)
                else:
                    with project_lock(p):result=export_project(p,request.get('destination',args.output_dir or '.'),request.get('name',args.filename or 'recording'),[ExportSettings(**s) for s in settings],request.get('source',args.source),request.get('companions',config.get('companions',[])),request.get('confirm',args.confirm_warnings),request.get('collision',config.get('collision','cancel')),cancel,lambda value:print(json.dumps(value),file=sys.stderr,flush=True))
            else:
                config.update({k:v for k,v in dict(mode=args.mode,output_dir=args.output_dir,filename=args.filename).items() if v is not None})
                config.setdefault('export_settings',[BUILTINS[args.export_preset]])
                if args.confirm_warnings:config['confirm_quality']=True
                result=Orchestrator(p,cancel,lambda value:print(json.dumps(value),file=sys.stderr,flush=True)).run(config,args.stage if args.command=='stage' else None,args.resume)
        print(json.dumps(result,allow_nan=False),flush=True)
        if args.output and args.command!='report':atomic_json(args.output,result)
        return 3 if result.get('status')=='Awaiting review' else 130 if result.get('status')=='Cancelled' else 1 if result.get('status')=='Failed' else 0
    except Exception as exc:
        code=130 if isinstance(exc,CancelledError) else 3 if isinstance(exc,ReviewRequired) else 1
        result=dict(status='Cancelled' if code==130 else 'Awaiting review' if code==3 else 'Failed',error=str(exc))
        print(json.dumps(result))
        if args.output:atomic_json(args.output,result)
        return code
if __name__=='__main__':sys.exit(main())
