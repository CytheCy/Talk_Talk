"""Local export, independent decoded validation and atomic portable bundles."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from .pipeline import Pipeline, audio_info, fingerprint, atomic_json
from .leveling import run, measure
from .cancellation import check_cancel

FORMATS = {'wav': ('pcm_s24le','pcm_s16le','pcm_s32le','pcm_f32le'), 'flac': ('flac',),
           'mp3': ('libmp3lame',), 'm4a': ('aac',), 'ogg': ('libvorbis',), 'opus': ('libopus',)}
CODECS = {'wav': None, 'flac':'flac','mp3':'mp3','m4a':'aac','ogg':'vorbis','opus':'opus'}
LOSSLESS = ('wav','flac')
METADATA = ('title','artist','album','track','date','genre','description','copyright')

class ReviewRequired(ValueError):
    pass

@dataclass
class ExportSettings:
    format: str = 'wav'
    codec: str = 'pcm_s24le'
    sample_rate: int = 0
    channels: int = 0
    bit_depth: int = 24
    bitrate: int = 192
    mode: str = 'cbr'
    quality: int = 3
    compression: int = 5
    true_peak: float = -1.5
    corrective_peak: bool = False
    metadata: dict | None = None
    artwork: str = ''

    def validate(self, available=None):
        if self.format not in FORMATS or self.codec not in FORMATS[self.format]:raise ValueError('Incompatible container and codec')
        if available is not None and self.codec not in available.get(self.format,[]):raise ValueError('Encoder unavailable: '+self.codec)
        if self.sample_rate not in (0,8000,12000,16000,22050,24000,32000,44100,48000,88200,96000,192000):raise ValueError('Unsupported sample rate')
        if self.channels not in (0,1,2) or self.bit_depth not in (16,24,32):raise ValueError('Unsupported channel configuration or bit depth')
        if self.mode not in ('vbr','cbr') or not 6<=self.bitrate<=512 or not 0<=self.quality<=10 or not 0<=self.compression<=12:raise ValueError('Invalid encoder options')
        if self.format=='opus' and self.sample_rate not in (0,8000,12000,16000,24000,48000):raise ValueError('Opus requires a supported rate; use 48 kHz')
        if self.format=='ogg' and self.mode!='vbr':raise ValueError('Vorbis exports use quality-based VBR; select VBR')
        if self.format=='m4a' and self.mode!='cbr':raise ValueError('AAC uses bitrate mode in this application')
        if not math.isfinite(self.true_peak) or not -9<=self.true_peak<=0:raise ValueError('Invalid true peak ceiling')
        if any(k not in METADATA or not isinstance(v,str) or '\x00' in v for k,v in (self.metadata or {}).items()):raise ValueError('Unsupported metadata field/value')
        if self.artwork and (self.format not in ('mp3','m4a','flac') or not Path(self.artwork).is_file()):raise ValueError('Cover artwork unsupported or missing')
        return self

BUILTINS = {
 'Master Recording':asdict(ExportSettings()),
 'Podcast':asdict(ExportSettings(format='mp3',codec='libmp3lame',sample_rate=48000,channels=1,bitrate=128)),
 'High-Quality Podcast':asdict(ExportSettings(format='mp3',codec='libmp3lame',sample_rate=48000)),
 'Video Narration':asdict(ExportSettings(sample_rate=48000)),
 'Lossless Archive':asdict(ExportSettings(format='flac',codec='flac')),
 'Web Audio':asdict(ExportSettings(format='opus',codec='libopus',sample_rate=48000,channels=1,bitrate=96,mode='vbr')),
 'Custom':asdict(ExportSettings()),
}

class Presets:
    def __init__(self,pipeline):
        self.pipeline=pipeline
        self.values=pipeline.data.setdefault('export_presets',json.loads(json.dumps(BUILTINS)))
    def save(self,name,value,old=None):
        if not name.strip():raise ValueError('Preset name required')
        ExportSettings(**value).validate()
        if old and old!=name:
            if name in self.values:raise ValueError('Preset already exists')
            self.values.pop(old)
        self.values[name]=value;self.pipeline.data['export_preset']=name;self.pipeline.save()
    def delete(self,name):
        if name in BUILTINS:raise ValueError('Only custom presets can be deleted')
        self.values.pop(name);self.pipeline.save()
    def restore(self):
        self.values.update(json.loads(json.dumps(BUILTINS)));self.pipeline.save()
    def export_file(self,path):atomic_json(path,dict(version=1,presets=self.values))
    def import_file(self,path):
        data=json.loads(Path(path).read_text())
        if data.get('version')!=1:raise ValueError('Unsupported preset version')
        for value in data['presets'].values():ExportSettings(**value).validate()
        self.values.update(data['presets']);self.pipeline.save()

def capabilities():
    result=subprocess.check_output(['ffmpeg','-hide_banner','-encoders'],stderr=subprocess.STDOUT,text=True)
    encoders={line.split()[1] for line in result.splitlines() if re.match(r'^ A[.A-Z]{5}\s',line)}
    return {f:[c for c in codecs if c in encoders] for f,codecs in FORMATS.items() if any(c in encoders for c in codecs)}

def select_source(pipeline,kind='leveled'):
    d=pipeline.data
    source={'original':d.get('original'),'denoised':pipeline.active,'edited':pipeline.leveling_input,'leveled':pipeline.export_input}.get(kind)
    if not source:raise ValueError(kind+' artifact unavailable or stale; explicitly select an earlier artifact if desired')
    source=dict(source)
    expected=source.get('output_hash',source['id'])
    if not Path(source['path']).is_file() or fingerprint(source['path'])!=expected:raise ValueError('Missing, corrupt or changed source artifact')
    probe=probe_audio(source['path'])
    if probe['codec_name'] not in ('flac','alac') and not probe['codec_name'].startswith('pcm_'):raise ValueError('Export requires a lossless pipeline source')
    source['export_stage']=kind
    return source

def probe_audio(path):
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))
    stream=next(s for s in data['streams'] if s['codec_type']=='audio')
    return {**stream,'format':data['format']}

def warnings_for(pipeline,source,settings):
    warnings=list(source.get('warnings',[]))
    from .leveling import quality_comparison
    comparison=quality_comparison(source.get('input_measurements',{}),source.get('output_measurements',{}))
    if comparison['status']=='worsened' and not source.get('fallback'):warnings.append('Materially worsened speech-level consistency')
    if source['channels']>1 and settings.channels==1:warnings.append('Stereo to mono downmix may cause cancellation or level changes; audition the result')
    if pipeline.data.get('editing_plan',{}).get('conflicts'):warnings.append('Unresolved destructive edit conflicts exist')
    transcript=transcript_for(pipeline,source)
    if not transcript.get('words'):warnings.append('Transcript alignment unavailable')
    elif any(w.get('requires_edit_review') or w.get('uncertain') for w in transcript['words']):warnings.append('Transcript alignment contains uncertain or partially removed words')
    return list(dict.fromkeys(warnings))

def transcript_for(pipeline,source,original=False):
    if original or source.get('export_stage') in ('original','denoised'):
        if source.get('export_stage')=='original' and pipeline.data.get('transcript',{}).get('source_id')!=source['id']:return {}
        return pipeline.data.get('transcript',{})
    path=source.get('transcript_path')
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else {}

def subtitles(words,kind='srt',max_words=10,max_seconds=5.):
    if not 1<=max_words<=100 or not .1<=max_seconds<=30:raise ValueError('Invalid subtitle segmentation')
    cues=[];group=[];previous=0.
    for word in words:
        a,b=word.get('start'),word.get('end')
        if a is None or b is None:continue
        a=max(previous,round(a,3));b=round(b,3)
        if b<=a:continue
        if group and (len(group)>=max_words or b-group[0][0]>max_seconds):cues.append(group);group=[]
        group.append((a,b,word['text'].replace('\n',' ').replace('-->','→')));previous=b
    if group:cues.append(group)
    def stamp(t):
        ms=round(t*1000);s,ms=divmod(ms,1000);m,s=divmod(s,60);h,m=divmod(m,60)
        return f'{h:02}:{m:02}:{s:02}'+(',' if kind=='srt' else '.')+f'{ms:03}'
    return ('WEBVTT\n\n' if kind=='vtt' else '')+'\n\n'.join((str(i+1)+'\n' if kind=='srt' else '')+stamp(g[0][0])+' --> '+stamp(g[-1][1])+'\n'+' '.join(w[2] for w in g) for i,g in enumerate(cues))+'\n'

def safe_name(value):
    value=re.sub(r'[^\w. -]+','_',value).strip(' .')[:120]
    if not value or value in ('.','..'):raise ValueError('Filename is empty')
    return value

def estimate_size(source,s):
    rate=s.sample_rate or source['sample_rate'];channels=s.channels or source['channels']
    return round(source['duration']*(rate*channels*s.bit_depth/8 if s.format=='wav' else s.bitrate*125)) if s.format!='flac' else None

def validate_output(path,source,s,cancel=None,speech=()):
    probe=probe_audio(path);rate=s.sample_rate or source['sample_rate'];channels=s.channels or source['channels']
    expected=s.codec if s.format=='wav' else CODECS[s.format]
    failures=[];warnings=[]
    if probe['codec_name']!=expected:failures.append('Unexpected codec')
    # Opus decoders expose a 48 kHz playback clock regardless of input rate.
    if int(probe['sample_rate'])!=(48000 if s.format=='opus' else rate):failures.append('Unexpected sample rate')
    if int(probe['channels'])!=channels:failures.append('Unexpected channels')
    with tempfile.TemporaryDirectory(prefix='auk-export-validation-') as temp:
        decoded=Path(temp)/'decoded.wav'
        run(['-v','error','-i',path,'-map','0:a:0','-c:a','pcm_f32le','-rf64','auto',decoded],cancel)
        measurements=measure(decoded,speech,cancel=cancel)
    tolerance=1/rate if s.format in LOSSLESS else max(.12,2048/rate)
    delta=measurements['duration']-source['duration']
    if abs(delta)>tolerance:failures.append('Decoded duration mismatch')
    if s.format=='wav' and s.sample_rate in (0,source['sample_rate']) and s.channels in (0,source['channels']) and source.get('sample_count') is not None and measurements['sample_count']!=source['sample_count']:failures.append('Exact WAV sample count mismatch')
    if measurements['true_peak_db'] is not None and measurements['true_peak_db']>s.true_peak+.05:warnings.append('Encoded true peak exceeds configured ceiling')
    if measurements['clipped_samples']:warnings.append('Decoded audio contains clipping')
    elif measurements['sample_peak_db'] is not None and measurements['sample_peak_db']>=-.001:warnings.append('Decoded samples reach full-scale saturation; possible clipping')
    if s.format not in LOSSLESS:warnings.append('Lossy timing depends on player support for encoder delay/padding; lossless WAV is authoritative')
    tags={k.lower():v for k,v in {**probe['format'].get('tags',{}),**probe.get('tags',{})}.items()}
    for key,value in (s.metadata or {}).items():
        if value and tags.get(key)!=value:warnings.append('Metadata not retained verbatim: '+key)
    return dict(version=1,status='Failed' if failures else 'Passed with warnings' if warnings else 'Passed',failures=failures,warnings=warnings,measurements=measurements,codec=probe['codec_name'],bytes=Path(path).stat().st_size,sha256=fingerprint(path),duration_delta_seconds=delta,timing_tolerance_seconds=tolerance,metadata=tags,container_duration=probe['format'].get('duration'),timing_reference='decoded playback; WAV authoritative')

def encode(source,target,s,cancel=None):
    probe=probe_audio(source['path']);rate=s.sample_rate or source['sample_rate'];channels=s.channels or source['channels']
    args=['-v','error','-i',source['path']]
    if s.artwork:args+=['-i',s.artwork]
    args+=['-map','0:a:0','-map_metadata','-1']
    if s.artwork:args+=['-map','1:v:0','-c:v','copy','-disposition:v:0','attached_pic']
    filters=[]
    if s.corrective_peak:
        measured=source.get('output_measurements') or measure(source['path'],cancel=cancel)
        if measured['true_peak_db'] is not None:filters.append(f"volume={min(0,s.true_peak-measured['true_peak_db']-1)}dB")
    # Triangular dither when quantizing floating/wider PCM to integer PCM/FLAC.
    if s.format in LOSSLESS and (probe.get('sample_fmt','').startswith(('flt','dbl')) or int(probe.get('bits_per_raw_sample') or probe.get('bits_per_sample') or 0)>s.bit_depth):
        filters.append('aresample=dither_method=triangular:osf='+('s16' if s.bit_depth==16 else 's32')+f':output_sample_bits={s.bit_depth}')
    if filters:args+=['-af',','.join(filters)]
    codec=s.codec
    if s.format=='wav':codec={16:'pcm_s16le',24:'pcm_s24le',32:'pcm_s32le'}[s.bit_depth] if s.codec!='pcm_f32le' else s.codec
    args+=['-ar',rate,'-ac',channels,'-c:a',codec]
    if s.format=='wav':args+=['-rf64','auto']
    elif s.format=='flac':args+=['-compression_level',s.compression,'-sample_fmt','s16' if s.bit_depth==16 else 's32']
    elif s.mode=='vbr' and s.format in ('mp3','ogg'):args+=['-q:a',min(9,s.quality)]
    else:args+=['-b:a',str(s.bitrate)+'k']
    if s.format=='opus':args+=['-vbr','on' if s.mode=='vbr' else 'off','-compression_level',min(10,s.compression)]
    for key,value in (s.metadata or {}).items():
        if value:args+=['-metadata',key+'='+value]
    run([*args,target],cancel)

def summary(pipeline):
    d=pipeline.data;plan=d.get('editing_plan',{});output=pipeline.export_input or pipeline.leveling_input
    rows=plan.get('rows',[]);applied=[r for r in rows if r.get('included')]
    events=[e for key in ('events','filler_events','pause_events') for e in d.get(key,[])]
    operations=plan.get('operations',[])
    stage_ids={stage:{r['event']['id'] for r in applied if r['event']['stage']==stage} for stage in ('unwanted','fillers','pauses')}
    return dict(version=1,original_duration=(d.get('original') or {}).get('duration'),edited_duration=(pipeline.leveling_input or {}).get('duration'),time_removed=(plan.get('source_samples',0)-plan.get('output_samples',0))/plan['source']['sample_rate'] if plan else None,applied_decisions={action:sum(op['action']==action for op in operations) for action in ('Remove','Silence','Reduce Volume')},applied_event_decisions=len({r['event']['id'] for r in applied if r['event']['action']!='Keep'}),applied_by_stage={stage:sum(bool(stage_ids[stage].intersection(op.get('event_ids',[]))) for op in operations) for stage in stage_ids},proposed_decisions=len(events),rejected=sum(e.get('review_status')=='rejected' for e in events),unresolved=sum(e.get('review_status')=='pending' for e in events),original_measurements=d.get('original_measurements'),final_measurements=(output or {}).get('output_measurements'),history=d.get('automation',{}).get('history',[]),stages=d['stages'])

def export_project(pipeline,destination,name,settings_list,kind='leveled',companions=(),confirm=False,collision='cancel',cancel=None,progress=None):
    """Publish one atomic directory; all files independently validated before commit."""
    source=select_source(pipeline,kind);available=capabilities();settings_list=[s.validate(available) for s in settings_list]
    if not settings_list:raise ValueError('Select an audio format')
    if len({s.format for s in settings_list})!=len(settings_list):raise ValueError('Duplicate audio formats')
    warnings=list(dict.fromkeys(w for s in settings_list for w in warnings_for(pipeline,source,s)))
    if warnings and not confirm:raise ReviewRequired('\n'.join(warnings))
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True);name=safe_name(name);final=destination/name
    if final.exists():
        if collision=='rename':
            i=2
            while final.exists():final=destination/(name+f'-{i}');i+=1
        elif collision!='overwrite':raise FileExistsError('Output exists; choose Rename or a new name. Existing successful bundles are retained.')
    if shutil.disk_usage(destination).free<source['duration']*source['sample_rate']*source['channels']*12+10_000_000:raise OSError('Insufficient disk space')
    started=time.monotonic();records=[]
    with tempfile.TemporaryDirectory(prefix='.export-',dir=destination) as tmp:
        tmp=Path(tmp)
        for i,s in enumerate(settings_list):
            check_cancel(cancel);filename=name+'.'+s.format;target=tmp/filename
            if progress:progress(dict(progress=i/len(settings_list),message='Encoding '+filename))
            encode(source,target,s,cancel)
            # Validate the effective PCM encoder selected by bit depth.
            effective=replace(s,codec={16:'pcm_s16le',24:'pcm_s24le',32:'pcm_s32le'}[s.bit_depth]) if s.format=='wav' and s.codec!='pcm_f32le' else s
            validation=validate_output(target,source,effective,cancel,source.get('speech_regions',()))
            if validation['failures']:raise ValueError('; '.join(validation['failures']))
            material=[w for w in validation['warnings'] if 'timing depends' not in w]
            if material and not confirm:raise ReviewRequired('\n'.join(material))
            records.append(dict(path=filename,settings=asdict(s),validation=validation))
        transcript=transcript_for(pipeline,source);words=transcript.get('words',[])
        for item in companions:
            target=tmp/(name+'.'+item)
            if item in ('txt','md'):target.write_text(' '.join(w['text'] for w in words)+'\n')
            elif item=='timestamped.txt':target.write_text('\n'.join(f"[{w.get('start')}] {w['text']}" for w in words)+'\n')
            elif item in ('srt','vtt'):target.write_text(subtitles(words,item,**pipeline.data.get('subtitle_settings',{})))
            elif item=='words.json':atomic_json(target,dict(version=1,timeline=kind,alignment_uncertain=any(w.get('requires_edit_review') or w.get('start') is None for w in words),transcript=transcript))
            elif item in ('original.txt','original.md','original.srt','original.vtt','original.words.json'):
                original=pipeline.data.get('transcript') or {};original_words=original.get('words',[])
                if item.endswith(('txt','md')):target.write_text(' '.join(w['text'] for w in original_words)+'\n')
                elif item.endswith(('srt','vtt')):target.write_text(subtitles(original_words,item.rsplit('.',1)[1],**pipeline.data.get('subtitle_settings',{})))
                else:atomic_json(target,dict(version=1,timeline='source',transcript=original))
            elif item=='leveling.json':atomic_json(target,dict(version=1,stage=pipeline.data['stages'].get('leveling'),settings=pipeline.data.get('leveling_settings')))
            elif item=='original.json':atomic_json(target,dict(version=1,timeline='source',transcript=pipeline.data.get('transcript')))
            elif item=='timeline.json':
                if not source.get('timeline_path'):raise ValueError('Selected source has no edited timeline mapping')
                shutil.copyfile(source['timeline_path'],target)
            elif item=='edits.json':atomic_json(target,dict(version=1,plan=pipeline.data.get('editing_plan'),decisions={k:pipeline.data.get(k,[]) for k in ('events','filler_events','pause_events')}))
            elif item=='measurements.json':atomic_json(target,dict(version=1,settings=source.get('settings'),before=source.get('input_measurements'),after=source.get('output_measurements'),encoded=records))
            elif item=='report.md':target.write_text('# Processing report\n\nUnavailable measurements are null. Numerical results do not establish audible quality.\n\n```json\n'+json.dumps(summary(pipeline),indent=2)+'\n```\n')
            else:raise ValueError('Unknown companion: '+item)
        if fingerprint(source['path'])!=source.get('output_hash',source['id']):raise ValueError('Source changed during export')
        if select_source(pipeline,kind).get('id')!=source['id']:raise ValueError('Source selection changed during export')
        manifest=dict(version=1,source={k:v for k,v in source.items() if k not in ('path','timeline_path','transcript_path','gain_path')},audio=records,transcript_timelines={'cleaned':'selected audio output','original.*':'Stage 3 source timeline, not edited audio'},warnings=warnings,limitations=['Human listening not performed','Lossless WAV timeline authoritative; lossy player timing may differ'],elapsed_seconds=time.monotonic()-started,files=[dict(path=p.name,sha256=fingerprint(p),bytes=p.stat().st_size) for p in sorted(tmp.iterdir())])
        atomic_json(tmp/(name+'.manifest.json'),manifest);check_cancel(cancel)
        backup=None
        if final.exists() and collision=='overwrite':
            backup=destination/(final.name+'.previous-'+str(time.time_ns()));os.rename(final,backup)
        try:os.rename(tmp,final)
        except Exception:
            if backup is not None:os.rename(backup,final)
            raise
    pipeline.data.setdefault('exports',[]).append(dict(path=str(final),manifest=name+'.manifest.json',source_id=source['id'],elapsed_seconds=manifest['elapsed_seconds']))
    pipeline.data['stages']['export']=dict(status='complete',source_id=source['id'],path=str(final));pipeline.save()
    if progress:progress(dict(progress=1,message='Validated bundle: '+str(final)))
    return dict(directory=str(final),manifest=manifest)

def verify_bundle(directory):
    directory=Path(directory);manifest=json.loads(next(directory.glob('*.manifest.json')).read_text())
    for item in manifest['files']:
        path=(directory/item['path']).resolve()
        if not path.is_relative_to(directory.resolve()) or fingerprint(path)!=item['sha256']:raise ValueError('Bundle integrity failure: '+item['path'])
    return True


def export_standalone(pipeline,destination,name,settings,kind='leveled',confirm=False,collision='cancel',cancel=None,progress=None):
    """Commit a validated standalone file, without sidecars; preserve replaced files."""
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True)
    target=destination/(safe_name(name)+'.'+settings.format)
    protected=[pipeline.data.get('original'),pipeline.active,pipeline.leveling_input,pipeline.export_input]
    if any(a and Path(a['path']).resolve()==target for a in protected):raise ValueError('Cannot overwrite a pipeline artifact')
    if target.exists():
        if collision=='rename':
            i=2
            while target.exists():target=destination/(safe_name(name)+f'-{i}.'+settings.format);i+=1
        elif collision!='overwrite':raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix='.standalone-',dir=destination) as work:
        # A private pipeline copy avoids recording temporary bundle paths in project state.
        private=Pipeline(Path(work)/'private.json');private.data=json.loads(json.dumps(pipeline.data))
        result=export_project(private,work,'audio',[settings],kind,confirm=confirm,cancel=cancel,progress=progress)
        audio=Path(result['directory'])/('audio.'+settings.format);check_cancel(cancel)
        if target.exists():os.rename(target,target.with_name(target.name+'.previous-'+str(time.time_ns())))
        os.link(audio,target)
        record=dict(path=str(target),source_id=select_source(pipeline,kind)['id'],validation=result['manifest']['audio'][0]['validation'])
        pipeline.data.setdefault('exports',[]).append(record);pipeline.data['stages']['export']=dict(status='complete',source_id=record['source_id'],path=str(target));pipeline.save()
    return record
