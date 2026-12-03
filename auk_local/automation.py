"""Persistent, dependency-aware orchestration over the existing local services."""
from pathlib import Path
from dataclasses import asdict
from contextlib import contextmanager
import fcntl
import json
import os
import subprocess
import tempfile
import time
from .pipeline import STAGES,Event,atomic_json,audio_info,fingerprint,Pipeline
from .edit_plan import digest,compile_plan,RenderSettings
from .cancellation import check_cancel,CancelledError
from .exporting import ReviewRequired,ExportSettings,export_project,select_source
ROOT=Path(__file__).resolve().parents[1]
DEFAULTS=dict(mode='manual',enabled=list(STAGES),review_stops=['before-editing','before-export'],uncertain='preserve',approve_vocal_fillers=False,approve_sounds=False,sound_score=.9,approve_pauses=False,confirm_quality=False,manual_rules=[])

@contextmanager
def project_lock(pipeline):
    pipeline.path.parent.mkdir(parents=True,exist_ok=True)
    with pipeline.path.with_suffix('.lock').open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another pipeline operation owns this project')
        try:
            with pipeline.path.with_suffix('.gui.lock').open('a+') as gui:
                try:fcntl.flock(gui,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    gui.seek(0);owner=gui.read().strip()
                    if owner!=str(os.getppid()):raise RuntimeError('Project is open in the GUI; use its pipeline controls or close it before CLI writes')
            yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

class GUIProjectLease:
    """One GUI owns mutable project state; only its direct workers may write."""
    def __init__(self,pipeline):
        with project_lock(pipeline):
            self.stream=pipeline.path.with_suffix('.gui.lock').open('a+')
            try:fcntl.flock(self.stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:self.stream.close();raise RuntimeError('Project already open in another GUI')
            self.stream.seek(0);self.stream.truncate();self.stream.write(str(os.getpid()));self.stream.flush()
    def close(self):
        if not self.stream.closed:self.stream.close()


def approve(events,config):
    """Scores are thresholds, never calibrated probabilities. Ambiguity always wins."""
    output=[]
    for raw in events:
        e=dict(raw)
        if e.get('review_status') in ('approved','rejected') and e.get('manually_modified'):output.append(e);continue
        ambiguous=e.get('requires_review',True) or e.get('speech_overlap') or e.get('conflicts') or e.get('boundary_info',{}).get('stale')
        manual_rule=any(rule.get('source_id')==e['source_id'] and rule.get('stage')==e['stage'] and rule.get('category')==e['category'] and rule.get('action')==e['action'] and 0<e['end']-e['start']<=rule.get('maximum_duration',0) for rule in config.get('manual_rules',[]))
        allowed=not ambiguous and (manual_rule or e['stage']=='fillers' and e['category']=='Vocal fillers' and config.get('approve_vocal_fillers') or e['stage']=='pauses' and config.get('approve_pauses') or e['stage']=='unwanted' and config.get('approve_sounds') and e.get('score') is not None and e['score']>=config.get('sound_score',.9))
        e['enabled']=bool(allowed);e['review_status']='approved' if allowed else 'pending';output.append(e)
    return output

class Orchestrator:
    def __init__(self,pipeline,cancel=None,progress=None):
        self.p=pipeline;self.cancel=cancel;self.progress=progress;self.work=pipeline.path.parent/'automation-work';self.work.mkdir(parents=True,exist_ok=True)
    def emit(self,stage,status,**extra):
        if status=='Running':extra['owner_pid']=os.getpid()
        state=self.p.data.setdefault('automation',{});state.setdefault('stages',{}).setdefault(stage,{}).update(status=status,**extra);self.p.save()
        if self.progress:self.progress(dict(stage=stage,status=status,**extra))
    def command(self,args):
        with tempfile.TemporaryFile(mode='w+') as log:
            proc=subprocess.Popen(list(map(str,args)),cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
            try:
                while proc.poll() is None:check_cancel(self.cancel);time.sleep(.05)
                if proc.returncode:log.seek(0);raise RuntimeError(log.read()[-4000:])
            finally:
                if proc.poll() is None:
                    import signal
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    def signature(self,stage,config):
        d=self.p.data
        source=self.p.active
        settings={
            'noise':[d.get('original'),d.get('noise_settings'),[config.get(k) for k in ('instruction','device','quality')]],
            'unwanted':[source,d.get('detection_settings')],
            'fillers':[source,d.get('transcription_settings'),d.get('filler_settings'),d.get('filler_dictionary')],
            'pauses':[source,d.get('transcript'),d.get('events'),d.get('filler_events'),d.get('pause_settings')],
            'editing':[source,d.get('events'),d.get('filler_events'),d.get('pause_events'),d.get('vad'),d.get('editing_settings'),[config.get(k) for k in ('approve_vocal_fillers','approve_sounds','approve_pauses','sound_score','uncertain','manual_rules')]],
            'leveling':[self.p.leveling_input,d.get('leveling_settings'),d.get('vad')],
            'export':[self.p.export_input,config.get('export_settings'),config.get('companions'),config.get('output_dir'),config.get('filename'),d.get('export_settings')],
        }
        if stage=='leveling':
            from .leveling import ENGINE_VERSION
            return digest([stage,settings[stage],ENGINE_VERSION])
        return digest([stage,settings[stage]])

    def cached(self,stage,signature):
        state=self.p.data.get('automation',{}).get('stages',{}).get(stage,{})
        if state.get('status')!='Completed' or state.get('signature')!=signature:return False
        try:
            if stage in ('noise','editing','leveling'):select_source(self.p,{'noise':'denoised','editing':'edited','leveling':'leveled'}[stage])
            if stage=='export':
                from .exporting import verify_bundle
                verify_bundle(self.p.data['stages']['export']['path'])
            return True
        except (ValueError,OSError,StopIteration):return False
    def run(self,config=None,only=None,resume=False):
        config={**DEFAULTS,**self.p.data.get('automation_config',{}),**(config or {})}
        if config['mode'] not in ('manual','assisted','automatic') or config['uncertain'] not in ('preserve','review'):raise ValueError('Invalid automation policy')
        if not isinstance(config.get('sound_score'),(int,float)) or not 0<=config['sound_score']<=1:raise ValueError('Sound score threshold must be between 0 and 1; it is not a calibrated probability')
        if any(type(config.get(k)) is not bool for k in ('approve_vocal_fillers','approve_sounds','approve_pauses','confirm_quality')):raise ValueError('Approval controls must be explicit booleans')
        enabled=config['enabled']
        if any(s not in STAGES for s in enabled):raise ValueError('Unknown pipeline stage')
        with project_lock(self.p):
            self.p.data['automation_config']=config;state=self.p.data.setdefault('automation',{});state.setdefault('history',[])
            resume_point=state.pop('review_point',None) if resume else None
            if config['mode']=='manual' and only is None:return dict(status='Manual',message='Run individual stages and review in the tabs')
            for stage in ([only] if only else STAGES):
                if stage not in enabled:self.emit(stage,'Skipped');continue
                signature=self.signature(stage,config)
                if self.cached(stage,signature):continue
                if state.get('stages',{}).get(stage,{}).get('status')=='Completed':self.emit(stage,'Outdated')
                point='before-'+stage
                if point in config['review_stops'] and resume_point!=point:
                    state['review_point']=point;self.emit(stage,'Awaiting review');return dict(status='Awaiting review',stage=stage)
                start=time.monotonic();self.emit(stage,'Running',signature=signature)
                try:
                    check_cancel(self.cancel);self.execute(stage,config)
                    self.emit(stage,'Completed',signature=self.signature(stage,config),seconds=time.monotonic()-start)
                    state['history'].append(dict(stage=stage,seconds=time.monotonic()-start,settings=config,versions=self.p.data['stages'].get(stage,{})))
                    self.p.save()
                    if stage in config['review_stops'] or self.work.joinpath('pause').exists():
                        self.work.joinpath('pause').unlink(missing_ok=True);state['review_point']=stage;self.p.save();return dict(status='Awaiting review',stage=stage)
                except ReviewRequired as exc:
                    state['review_point']=point;self.emit(stage,'Awaiting review',error=str(exc));return dict(status='Awaiting review',stage=stage,error=str(exc))
                except CancelledError:
                    self.emit(stage,'Cancelled');return dict(status='Cancelled',stage=stage)
                except Exception as exc:
                    self.emit(stage,'Failed',error=str(exc));raise
            return dict(status='Completed')
    def execute(self,stage,config):
        d=self.p.data;source=self.p.active
        if stage=='noise':
            original=d.get('original')
            if not original or fingerprint(original['path'])!=original['id']:raise ValueError('Valid original recording required')
            output=self.work/('denoised-'+original['id'][:16]+'.wav')
            args=[ROOT/'auk-local','edit','--input',original['path'],'--output',output,'--instruction',config.get('instruction','Remove background noise'),'--device',config.get('device','hybrid'),'--quality',config.get('quality','compact'),'--resume']
            self.command(args);self.p.denoised(audio_info(output));report=output.with_suffix(output.suffix+'.json');d['stages']['noise']['execution']=json.loads(report.read_text()) if report.exists() else None;self.p.save();return
        if stage in ('unwanted','fillers','pauses','editing') and not source:raise ValueError('Stage requires valid denoised audio; enable noise or supply existing result')
        if source and fingerprint(source['path'])!=source['id']:raise ValueError('Stale denoised source')
        if stage=='unwanted':
            from .detection import DetectionSettings
            settings=d.get('detection_settings',asdict(DetectionSettings()));atomic_json(self.work/'detection-settings.json',settings)
            self.command([ROOT/'.venv-detection/bin/python','-m','auk_local.detection_worker','detect',source['path'],self.work/'unwanted.json',self.work/'detection-settings.json'])
            result=json.loads((self.work/'unwanted.json').read_text());self.p.set_events([Event(**e) for e in approve(result['events'],config)],source['id']);d['stages']['unwanted'].update(model=result.get('model'),device='CPU',settings=settings);self.p.save();return
        if stage=='fillers':
            from .fillers import detect,default_dictionary,FillerSettings
            atomic_json(self.work/'transcription-settings.json',d.get('transcription_settings',dict(model='small',backend='ct2',timing='attention',language='en')))
            self.command([ROOT/'.venv-transcription/bin/python','-m','auk_local.transcription_worker','transcribe',source['path'],self.work/'transcript.json',self.work/'transcription-settings.json'])
            self.p.set_transcript(json.loads((self.work/'transcript.json').read_text()))
            events=detect(d['transcript'],source,d.get('filler_dictionary',default_dictionary()),FillerSettings(**d.get('filler_settings',{})))
            self.p.set_events([Event(**e) for e in approve([asdict(e) for e in events],config)],source['id'],'fillers');d['stages']['fillers'].update(model=d['transcript'].get('model'),settings=d['transcript'].get('settings'),metrics=d['transcript'].get('metrics'),device='CPU');self.p.save();return
        if stage=='pauses':
            from .pauses import detect,PauseSettings
            if not d.get('vad') or d['vad']['source_id']!=source['id']:
                self.command([ROOT/'.venv-pauses/bin/python','-m','auk_local.pause_worker','analyze',source['path'],self.work/'vad.json'])
                d['vad']=json.loads((self.work/'vad.json').read_text())
            events=detect(d['vad'],source,PauseSettings(**d.get('pause_settings',{})),d.get('transcript'),d.get('events',[])+d.get('filler_events',[]))
            self.p.set_events([Event(**e) for e in approve([asdict(e) for e in events],config)],source['id'],'pauses');d['stages']['pauses']['execution']={k:v for k,v in d['vad'].items() if k not in ('frames','speech_intervals')};self.p.save();return
        if stage=='editing':
            from .audio_editing import render
            events=[e for key in ('events','filler_events','pause_events') for e in d.get(key,[])]
            events=approve(events,config)
            if config['uncertain']=='review' and any(e['review_status']=='pending' and e['action']!='Keep' for e in events):raise ReviewRequired('Unresolved destructive decisions require review')
            for key,s in [('events','unwanted'),('filler_events','fillers'),('pause_events','pauses')]:d[key]=[e for e in events if e['stage']==s]
            plan=compile_plan(source,events,d.get('transcript'),d.get('vad'),RenderSettings(**d.get('editing_settings',{})))
            if plan['conflicts']:raise ReviewRequired('Conflicting destructive edits')
            d['editing_plan']=plan;output=render(plan,self.work/'edited',d.get('transcript'),self.cancel,self.progress)
            self.p.invalidate_leveling();d['stages']['editing']=dict(status='complete',output=output);self.p.save();return
        if stage=='leveling':
            from .leveling import render,Settings
            source=self.p.leveling_input
            if not source:raise ValueError('Valid Stage 5 output required')
            output=render(source,self.work/'leveled',Settings(**d.get('leveling_settings',{})),d.get('vad'),self.cancel,self.progress)
            d['stages']['leveling']=dict(status='complete',output=output);self.p.save()
            if output['warnings'] and not config['confirm_quality']:raise ReviewRequired('; '.join(output['warnings']))
            return
        if stage=='export':
            return export_project(self.p,config.get('output_dir',str(self.work/'exports')),config.get('filename','recording'),[ExportSettings(**s) for s in config.get('export_settings',[d.get('export_settings',{})])],config.get('export_source','leveled'),config.get('companions',[]),config['confirm_quality'],config.get('collision','cancel'),self.cancel,self.progress)
        raise ValueError('Unknown stage')
