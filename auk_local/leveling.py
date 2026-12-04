"""Stage 6: streaming CPU DSP, protected amplitude envelopes and verified artifacts."""
from dataclasses import dataclass, asdict, replace, field
from pathlib import Path
from datetime import datetime, timezone
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from .pipeline import atomic_json, fingerprint, audio_info
from .edit_plan import digest, Timeline
from .cancellation import check_cancel

ENGINE_VERSION = 'stage6-2.3'

@dataclass
class Settings:
    preset: str = 'Balanced Narration'
    method: str = 'Existing Dynamic Normalization'
    target_speech_db: float = -20
    phrase_amplification_db: float = 9
    phrase_attenuation_db: float = 12
    minimum_phrase_seconds: float = .4
    transition_seconds: float = .2
    natural_emphasis: float = .35
    authorized_methods: list = field(default_factory=list)
    dynamic: bool = True
    leveling_strength: float = .7
    frame_ms: int = 250
    smoothing: int = 15
    max_gain_db: float = 12
    rms_db: float = -16.5
    threshold_db: float = -40
    headroom_db: float = -1
    coupling: bool = True
    compression: bool = True
    compressor_db: float = -18
    ratio: float = 3
    attack_ms: float = 15
    release_ms: float = 200
    knee_db: float = 9
    makeup_db: float = 0
    detection: str = 'rms'
    loudness: bool = True
    target_lufs: float = -19
    true_peak: float = -1.5
    lra: float = 11
    policy: str = 'linear'
    protect_non_speech: bool = True
    protect_reduced: bool = True
    speech_gain_db: float = 12
    noise_gain_db: float = 0
    activity_threshold: float = .5
    boundary_ms: float = 150
    pcm: str = 'FLOAT'
    fallback: str = 'none'

    def validate(self):
        if self.method not in METHODS+('Automatic Selection',):raise ValueError('Invalid leveling method')
        if any(m not in METHODS for m in self.authorized_methods):raise ValueError('Invalid authorized method')
        if self.method=='Automatic Selection' and not self.authorized_methods:raise ValueError('Explicitly authorize at least one method')
        if self.fallback not in ('none','retain-edited'):raise ValueError('Invalid conservative fallback')
        ranges = dict(target_speech_db=(-60,-5),phrase_amplification_db=(0,24),phrase_attenuation_db=(0,30),minimum_phrase_seconds=(.1,5),transition_seconds=(.02,2),natural_emphasis=(0,1),leveling_strength=(0,1),frame_ms=(10,8000),smoothing=(3,301),max_gain_db=(0,40),rms_db=(-70,0),threshold_db=(-96,0),headroom_db=(-20,0),compressor_db=(-60,0),ratio=(1,20),attack_ms=(.01,2000),release_ms=(.01,9000),knee_db=(0,18),makeup_db=(0,36),target_lufs=(-70,-5),true_peak=(-9,0),lra=(1,50),speech_gain_db=(0,40),noise_gain_db=(0,12),activity_threshold=(0,1),boundary_ms=(10,2000))
        for k,(lo,hi) in ranges.items():
            v=getattr(self,k)
            if not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid '+k)
        if int(self.smoothing)!=self.smoothing or self.smoothing%2!=1:raise ValueError('Gain smoothing must be an odd integer')
        if int(self.frame_ms)!=self.frame_ms:raise ValueError('Frame length must be integer milliseconds')
        if self.detection not in ('rms','peak') or self.policy not in ('linear','dynamic') or self.pcm not in ('FLOAT','DOUBLE','PCM_24'):raise ValueError('Invalid processing policy or format')
        for k in ('dynamic','compression','loudness','coupling','protect_non_speech','protect_reduced'):
            if type(getattr(self,k)) is not bool:raise ValueError('Invalid '+k)
        return self

METHODS=('Existing Dynamic Normalization','Phrase-Aware Leveling','Loudness Only','No Leveling')

PRESETS = {
 'Natural Narration': asdict(replace(Settings(),preset='Natural Narration',leveling_strength=.4,max_gain_db=6,speech_gain_db=6,ratio=1.7,rms_db=-20,smoothing=21)),
 'Balanced Narration': asdict(Settings()),
 'Strong Leveling': asdict(replace(Settings(),preset='Strong Leveling',leveling_strength=1,max_gain_db=15,speech_gain_db=15,ratio=4,rms_db=-15,smoothing=9,headroom_db=-2)),
 'Loudness Only': asdict(replace(Settings(),preset='Loudness Only',method='Loudness Only',dynamic=False,compression=False)),
}

for _name,_emphasis,_gain in [('Natural Narration',.55,6),('Balanced Narration',.35,9),('Strong Leveling',.1,12)]:
    _label='Phrase-Aware '+_name
    PRESETS[_label]=asdict(replace(Settings(),preset=_label,method='Phrase-Aware Leveling',natural_emphasis=_emphasis,phrase_amplification_db=_gain,compression=False))

def preset_save(collection,name,settings,old=None):
    if not name.strip() or name in PRESETS or name=='Custom':raise ValueError('Choose a unique custom preset name')
    value=asdict(Settings(**settings).validate());value['preset']=name
    if old and old!=name:collection.pop(old,None)
    collection[name]=value

def amp(db):return 10**(db/20)
def db(value):return 20*math.log10(value) if value>0 else None

def capabilities():
    version=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0]
    filters=subprocess.check_output(['ffmpeg','-hide_banner','-filters'],text=True,stderr=subprocess.STDOUT)
    required=('dynaudnorm','acompressor','loudnorm','ebur128','astats')
    missing=[f for f in required if not re.search(r'\b'+f+r'\b',filters)]
    if missing:raise RuntimeError('FFmpeg missing filters: '+', '.join(missing))
    return dict(version=version,filters=list(required))

def run(args,cancel=None):
    check_cancel(cancel)
    with tempfile.TemporaryFile(mode='w+') as log:
        p=subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-nostats','-y',*map(str,args)],stdout=subprocess.DEVNULL,stderr=log)
        try:
            while p.poll() is None:
                check_cancel(cancel);time.sleep(.04)
            log.seek(0)
            if p.returncode:raise RuntimeError(log.read()[-4000:])
            return log.read()
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait()

def parse_loudnorm(log):
    matches=re.findall(r'\{\s*"input_i".*?\}',log,re.S)
    if not matches:raise ValueError('Missing FFmpeg loudness measurement')
    data=json.loads(matches[-1])
    for k,v in list(data.items()):
        if k=='normalization_type':continue
        x=float(v);data[k]=x if math.isfinite(x) else None
    return data

def parse_ebur128(log):
    summary=log.rsplit('Summary:',1)[-1]
    result={}
    for key,pattern in [('input_i',r'I:\s*([-\d.inf]+) LUFS'),('input_lra',r'LRA:\s*([-\d.inf]+) LU'),('input_tp',r'Peak:\s*([-\d.inf]+) dBFS')]:
        match=re.search(pattern,summary)
        if not match:raise ValueError('Missing independent EBU R128 measurement: '+key)
        value=float(match.group(1));result[key]=value if math.isfinite(value) else None
    if result['input_i'] is not None and result['input_i']<=-70:result['input_i']=None
    return result

def filters(s):
    result=[]
    if s.dynamic:result.append(f'dynaudnorm=f={int(s.frame_ms)}:g={int(s.smoothing)}:m={amp(s.max_gain_db)}:r={amp(s.rms_db)}:t={amp(s.threshold_db)}:p={amp(s.headroom_db)}:n={int(s.coupling)}')
    if s.compression:result.append(f'acompressor=threshold={amp(s.compressor_db)}:ratio={s.ratio}:attack={s.attack_ms}:release={s.release_ms}:knee={amp(s.knee_db)}:makeup={amp(s.makeup_db)}:detection={s.detection}')
    return ','.join(result) or 'anull'

def timed_words(words):
    """Keep usable word intervals; edited transcripts also retain untimed words."""
    return [w for w in words
            if all(isinstance(w.get(k),(int,float)) and not isinstance(w[k],bool)
                   and math.isfinite(w[k]) for k in ('start','end'))
            and 0<=w['start']<w['end']]

def regions(source,vad=None):
    """Map cached VAD onto retained output, with transcript fallback; never infer."""
    mapping=json.loads(Path(source['timeline_path']).read_text());timeline=Timeline.from_dict(mapping);rate=timeline.rate
    speech=[];protected=[]
    if vad and vad.get('source_id')==mapping['source_id']:
        speech=[(a,b,score) for a,b,score,*_ in vad.get('frames',[])]
        method='mapped cached VAD'
    else:
        transcript=json.loads(Path(source['transcript_path']).read_text())
        speech=[(w['start'],w['end'],1) for w in timed_words(transcript.get('words',[]))]
        # Derived transcript is already in output time.
        method='derived transcript (word boundaries only)' if speech else 'no speech evidence: amplification disabled outside known speech'
        speech=[(a,b,c) for a,b,c in speech]
        if speech:
            if not Path(source['timeline_path']).with_name('plan.json').exists():method+='; missing edit plan: whole-file amplification blocked'
            return speech,_protected(source,timeline),method
    mapped=[]
    for a,b,c in speech:
        mapped.extend((x/rate,y/rate,c) for x,y in timeline.map_interval(round(a*rate),round(b*rate)))
    if not Path(source['timeline_path']).with_name('plan.json').exists():method+='; missing edit plan: whole-file amplification blocked to protect unknown reductions'
    return mapped,_protected(source,timeline),method

def _protected(source,timeline):
    plan_path=Path(source['timeline_path']).with_name('plan.json')
    if not plan_path.exists():return [(0,source['duration'])]
    plan=json.loads(plan_path.read_text());rate=timeline.rate
    return [(x/rate,y/rate) for op in plan['operations'] if op['action'] in ('Silence','Reduce Volume') for x,y in timeline.map_interval(op['start'],op['end'])]

class SpeechIndex:
    """Union and prefix integrals keep long recordings O(windows log intervals)."""
    def __init__(self,speech,threshold):
        from .pauses import union
        self.spans=union([[a,b] for a,b,p in speech if p>=threshold])
        self.starts=[a for a,b in self.spans];self.prefix=[0.]
        for a,b in self.spans:self.prefix.append(self.prefix[-1]+b-a)
    def integral(self,t):
        from bisect import bisect_right
        i=bisect_right(self.starts,t)-1
        if i<0:return 0.
        a,b=self.spans[i];return self.prefix[i]+max(0,min(t,b)-a)
    def fraction(self,a,b):return max(0,self.integral(b)-self.integral(a))/max(1e-9,b-a)

def active_fraction(a,b,speech,threshold):
    index=speech if isinstance(speech,SpeechIndex) else SpeechIndex(speech,threshold)
    return index.fraction(a,b)

def phrases(index,gap=.3):
    groups=[]
    for a,b in index.spans:
        if groups and a-groups[-1][1]<=gap:groups[-1][1]=b
        else:groups.append([a,b])
    return [(a,b) for a,b in groups if b-a>=.4]

def measure(path,speech=(),threshold=.5,cancel=None):
    import numpy as np
    import soundfile as sf
    log=run(['-i',path,'-af','ebur128=peak=true','-f','null','-'],cancel)
    loud=parse_ebur128(log);timeline=[]
    speech=SpeechIndex(speech,threshold)
    starts=np.asarray(speech.starts);ends=np.asarray([b for _,b in speech.spans])
    for t,m,s in re.findall(r't:\s*([\d.]+).*?M:\s*([\-\d.]+)\s+S:\s*([\-\d.]+)',log):
        timeline.append([float(t),float(m) if float(t)>=.4 and float(m)>-70 else None,float(s) if float(t)>=3 and float(s)>-70 else None])
    levels=[];windows=[];power=0;count=0;clipped=0;peak=0
    with sf.SoundFile(path) as f:
        step=max(1,round(f.samplerate*.4))
        for start in range(0,len(f),step):
            check_cancel(cancel);x=f.read(step,dtype='float64',always_2d=True)
            if not np.isfinite(x).all():raise ValueError('Non-finite input samples')
            energy=float(np.sum(x*x));power+=energy;count+=x.size;peak=max(peak,float(np.max(np.abs(x),initial=0)));clipped+=int(np.sum(np.abs(x)>=1))
            level=db(math.sqrt(energy/max(1,x.size)));a=start/f.samplerate;b=(start+len(x))/f.samplerate
            active=active_fraction(a,b,speech,threshold)>=.5 and level is not None and level>-70
            if active:
                ts=(start+np.arange(len(x)))/f.samplerate
                ids=np.searchsorted(starts,ts,side='right')-1;mask=(ids>=0)&(ts<ends[np.maximum(0,ids)])
                level=db(float(np.sqrt(np.mean(x[mask]**2)))) if np.any(mask) else None
                active=level is not None and level>-70
            windows.append([a,b,level,active])
            if active:levels.append(level)
        info=dict(duration=len(f)/f.samplerate,sample_count=len(f),sample_rate=f.samplerate,channels=f.channels)
    phrase_levels=[];phrase_windows=[]
    with sf.SoundFile(path) as f:
        for a,b in phrases(speech):
            from bisect import bisect_left
            energy=0.;total=0
            lo=max(0,bisect_left(speech.starts,a)-1);hi=bisect_left(speech.starts,b)
            for sa,sb in speech.spans[lo:hi]:
                start=max(0,round(max(a,sa)*f.samplerate));end=min(len(f),round(min(b,sb)*f.samplerate));f.seek(start)
                for pos in range(start,end,65536):
                    check_cancel(cancel);x=f.read(min(65536,end-pos),always_2d=True);energy+=float(np.sum(x*x));total+=x.size
            level=db(math.sqrt(energy/max(1,total)))
            if level is not None and level>-70:phrase_levels.append(level);phrase_windows.append([a,b,level])
    speech_loudness=[m for t,m,_ in timeline if m is not None and speech.fraction(max(0,t-.4),t)>=.5]
    silent=peak==0
    info.update(integrated_lufs=None if silent or info['duration']<.4 else loud['input_i'],true_peak_db=loud['input_tp'] if not silent else None,lra=None if silent or info['duration']<3 else loud['input_lra'],sample_peak_db=db(peak),rms_db=db(math.sqrt(power/max(1,count))),clipped_samples=clipped,speech_p10_db=float(np.percentile(levels,10)) if levels else None,speech_p90_db=float(np.percentile(levels,90)) if levels else None,speech_variation_db=float(np.percentile(levels,90)-np.percentile(levels,10)) if len(levels)>=2 else None,speech_windows=windows,loudness_timeline=timeline,speech_window_seconds=.4,speech_loudness_p10_lufs=float(np.percentile(speech_loudness,10)) if speech_loudness else None,speech_loudness_p90_lufs=float(np.percentile(speech_loudness,90)) if speech_loudness else None,speech_loudness_variation_lu=float(np.percentile(speech_loudness,90)-np.percentile(speech_loudness,10)) if len(speech_loudness)>=2 else None)
    info['speech_window_variation_db']=info['speech_variation_db']
    info['speech_phrases']=phrase_windows
    from bisect import bisect_left,bisect_right
    momentary_times=[row[0] for row in timeline];info['phrase_momentary_loudness']=[]
    for a,b,_ in phrase_windows:
        values=[m for t,m,_ in timeline[bisect_left(momentary_times,a+.4):bisect_right(momentary_times,b)] if m is not None and speech.fraction(t-.4,t)>=.95]
        info['phrase_momentary_loudness'].append(dict(start=a,end=b,median_momentary_lufs=float(np.median(values)) if values else None,method='Median EBU R128 momentary LUFS; complete 400 ms speech windows required'))
    info['speech_phrase_p10_db']=float(np.percentile(phrase_levels,10)) if phrase_levels else None
    info['speech_phrase_p90_db']=float(np.percentile(phrase_levels,90)) if phrase_levels else None
    info['speech_variation_method']='speech-active phrase RMS (gaps <=300 ms joined, minimum 400 ms)' if len(phrase_levels)>=2 else '400 ms speech-active RMS windows'
    if len(phrase_levels)>=2:info['speech_variation_db']=float(np.percentile(phrase_levels,90)-np.percentile(phrase_levels,10))
    return info

def _write_envelope(original,candidate,path,s,speech,protected,cancel):
    """Use FFmpeg RMS gain per 20 ms, bounded and smoothed; apply to original samples.

    This preserves exact sample positions, including internal loudnorm resampling.
    Local gain is measured, not claimed to be FFmpeg's internal envelope.
    """
    import numpy as np
    import soundfile as sf
    times=[];gains=[];caps=[];flags=[];energies=[];activity=[]
    speech=SpeechIndex(speech,s.activity_threshold)
    protected=SpeechIndex([(a,b,1) for a,b in protected],.5)
    with sf.SoundFile(original) as a,sf.SoundFile(candidate) as b:
        if (len(a),a.samplerate,a.channels)!=(len(b),b.samplerate,b.channels):raise ValueError('Filter buffering/sample count mismatch; refusing timing repair')
        rate=a.samplerate;channels=a.channels;frames=len(a);step=max(1,round(.02*rate))
        for pos in range(0,frames,step):
            check_cancel(cancel);x=a.read(step,always_2d=True);y=b.read(step,always_2d=True);start=pos/rate;end=(pos+len(x))/rate
            gain=math.sqrt(float(np.sum(y*y))/max(1e-30,float(np.sum(x*x)))) if np.any(x) else 1
            speech_active=active_fraction(start,end,speech,s.activity_threshold)>=.5
            reduced=protected.fraction(start-s.boundary_ms/1000,end+s.boundary_ms/1000)>0 and s.protect_reduced
            cap=amp(s.speech_gain_db)
            # Candidate RMS must not boost a source transient past the ceiling.
            local_peak=float(np.max(np.abs(x),initial=0))
            if local_peak:cap=min(cap,amp(s.true_peak-.5)/local_peak)
            if s.protect_non_speech and not speech_active:cap=min(cap,amp(s.noise_gain_db))
            if reduced:cap=min(cap,1)
            times.append((pos+len(x)/2)/rate);gains.append(min(gain,cap));caps.append(cap);flags.append(reduced or not speech_active)
            energies.append(float(np.mean(x*x)));activity.append(speech_active and not reduced)
        gains=np.asarray(gains);caps=np.asarray(caps)
        if s.dynamic and any(activity):
            weights=np.asarray(activity,dtype=float);energy=np.asarray(energies)
            cumulative=np.r_[0.,np.cumsum(energy*weights)];counts=np.r_[0.,np.cumsum(weights)]
            phrase_rms=[]
            for start,end in phrases(speech):
                lo=int(np.searchsorted(times,start));hi=int(np.searchsorted(times,end))
                if counts[hi]>counts[lo]:phrase_rms.append((lo,hi,math.sqrt((cumulative[hi]-cumulative[lo])/(counts[hi]-counts[lo]))))
            eligible=[value for _,_,value in phrase_rms if value>amp(-70)]
            if len(eligible)>=2:
                reference=min(amp(s.rms_db),float(np.percentile(eligible,10))*amp(s.speech_gain_db))
                for lo,hi,value in phrase_rms:
                    if value>reference:gains[lo:hi]=np.minimum(gains[lo:hi],(reference/value)**s.leveling_strength)
        # Conservative minimum over nearby caps starts protection before boundaries.
        width=max(1,round(s.boundary_ms/20))
        safe=caps.copy()
        for shift in range(1,width+1):
            safe[shift:]=np.minimum(safe[shift:],caps[:-shift]);safe[:-shift]=np.minimum(safe[:-shift],caps[shift:])
        gains=np.minimum(gains,safe)
        # Smooth in log gain without exceeding protection ceilings.
        kernel=np.ones(2*width+1)/(2*width+1)
        if len(gains):gains=np.minimum(np.exp(np.convolve(np.pad(np.log(np.maximum(gains,1e-12)),width,mode='edge'),kernel,mode='valid')),safe)
        # Bidirectional slew limiting anticipates protected boundaries smoothly.
        if len(gains):
            logs=np.log(np.maximum(gains,1e-12));slew=math.log(amp(max(1,s.speech_gain_db)))/width
            for i in range(1,len(logs)):logs[i]=min(logs[i],logs[i-1]+slew)
            for i in range(len(logs)-2,-1,-1):logs[i]=min(logs[i],logs[i+1]+slew)
            gains=np.exp(logs)
        a.seek(0)
        with sf.SoundFile(path,'w',samplerate=rate,channels=channels,subtype=s.pcm,format='RF64') as out:
            for pos in range(0,frames,65536):
                check_cancel(cancel);x=a.read(65536,always_2d=True);env=np.interp((np.arange(len(x))+pos)/rate,times,gains);out.write(x*env[:,None])
    return dict(times=times,gain_db=[db(float(g)) for g in gains],uniform_gain_headroom_db=db(float(np.min(safe/np.maximum(gains,1e-30)))) if len(gains) else 0,protected=flags,label='Applied scalar gain before final uniform loudness/peak correction')

def quality_comparison(before,after):
    """Same mapped speech mask; flag >=1 dB AND >=10% worsening.

    This is a measurement guard, not an assessment of audible quality.
    """
    a=before.get('speech_variation_db');b=after.get('speech_variation_db')
    delta=b-a if a is not None and b is not None else None
    return dict(version=1,status='Not measured' if delta is None else 'worsened' if delta>=max(1.,abs(a)*.1) else 'acceptable',delta_db=delta,threshold_db=max(1.,abs(a)*.1) if a is not None else None,method=before.get('speech_variation_method'),audible_quality_established=False)


def render(source,directory,settings=None,vad=None,cancel=None,progress=None,preview=False):
    import soundfile as sf
    s=(settings or Settings()).validate();requested_settings=asdict(s)
    if s.method=='Automatic Selection':return automatic_render(source,directory,s,vad,cancel,progress,preview)
    if s.method=='Loudness Only':s=replace(s,dynamic=False,compression=False)
    if s.method=='No Leveling':s=replace(s,dynamic=False,compression=False,loudness=False)
    started=time.monotonic();check_cancel(cancel)
    capability=capabilities();path=Path(source['path']);directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    if fingerprint(path)!=source['output_hash']:raise ValueError('Stage 5 source hash changed')
    speech,protected,evidence=regions(source,vad)
    analysis_speech=analysis_regions(source,speech,protected,s.activity_threshold)
    metadata_hashes={str(Path(source[k])):fingerprint(source[k]) for k in ('timeline_path','transcript_path')}
    plan_file=Path(source['timeline_path']).with_name('plan.json')
    if plan_file.exists():metadata_hashes[str(plan_file)]=fingerprint(plan_file)
    key=digest([source['output_hash'],s.__dict__,capability,ENGINE_VERSION,speech,protected,metadata_hashes])
    if preview:
        for p in directory.glob('preview-*/manifest.json'):
            old=json.loads(p.read_text())
            if old.get('cache_key')==key and Path(old['path']).exists() and fingerprint(old['path'])==old['output_hash']:return old
    # Reclaim only private work directories whose owning process no longer exists.
    for abandoned in directory.glob('.leveling-*-*'):
        try:
            owner=int(abandoned.name.split('-')[1]);os.kill(owner,0)
        except ProcessLookupError:shutil.rmtree(abandoned)
        except (ValueError,PermissionError):pass
    meta=sf.info(path)
    if shutil.disk_usage(directory).free<meta.frames*meta.channels*28+10_000_000:raise OSError('Insufficient disk space')
    ident=('preview-' if preview else 'leveled-')+str(uuid.uuid4());final=directory/ident
    def update(f,message):
        if progress:progress(dict(progress=f,message=message,elapsed=time.monotonic()-started))
    with tempfile.TemporaryDirectory(prefix=f'.leveling-{os.getpid()}-',dir=directory) as tmp:
        tmp=Path(tmp);pre=tmp/'processed.wav';candidate=tmp/'candidate.wav';wav=tmp/'leveled.wav'
        update(.02,'Measuring edited input');before=measure(path,analysis_speech,s.activity_threshold,cancel)
        mode='disabled';first=None;second=None;warnings=[];chain='anull'
        if s.method=='No Leveling':
            shutil.copyfile(path,wav)
            envelope=dict(times=[],gain_db=[],protected=[],uniform_gain_headroom_db=0,label='No Leveling: exact Stage 5 bytes')
        elif s.method=='Loudness Only':
            envelope=write_uniform(path,wav,s,before,speech,protected,cancel)
            mode='uniform protected gain'
        elif s.method=='Phrase-Aware Leveling':
            from .phrase_leveling import write_phrases
            update(.2,'Measuring and leveling spoken phrases')
            envelope=write_phrases(source,wav,s,speech,protected,cancel,before['loudness_timeline']);mode='phrase gains with protected uniform loudness correction'
        else:
            chain=filters(s);update(.15,'Dynamic normalization and compression')
            run(['-v','error','-i',path,'-af',chain,'-ar',meta.samplerate,'-c:a','pcm_f32le','-rf64','auto',pre],cancel)
            mode='disabled';first=None;second=None;warnings=[]
            if s.loudness and before['rms_db'] is not None and meta.duration>=.4:
                base=f'loudnorm=I={s.target_lufs}:TP={s.true_peak}:LRA={s.lra}'
                update(.35,'Measuring post-compression loudness (pass 1)');first=parse_loudnorm(run(['-i',pre,'-af',base+':print_format=json','-f','null','-'],cancel))
                if all(first[k] is not None for k in ('input_i','input_tp','input_lra','input_thresh','target_offset')):
                    second=base+f":measured_I={first['input_i']}:measured_TP={first['input_tp']}:measured_LRA={first['input_lra']}:measured_thresh={first['input_thresh']}:offset={first['target_offset']}:linear={str(s.policy=='linear').lower()}:print_format=json"
                    update(.5,'Loudness pass 2');result=parse_loudnorm(run(['-i',pre,'-af',second,'-ar',meta.samplerate,'-c:a','pcm_f32le','-rf64','auto',candidate],cancel));mode=result['normalization_type']
                    if s.policy=='linear' and mode!='linear':warnings.append('FFmpeg fell back to dynamic normalization; peak or LRA targets prevented linear normalization.')
                else:shutil.copyfile(pre,candidate);mode='undefined';warnings.append('Loudness is undefined; normalization skipped.')
            else:shutil.copyfile(pre,candidate)
            if not speech:warnings.append('No mapped speech evidence; conservative non-speech gain limits apply. No inference was rerun.')
            if 'missing edit plan' in evidence:warnings.append(evidence)
            update(.68,'Applying bounded speech protection');envelope=_write_envelope(path,candidate,wav,s,speech,protected,cancel)
        if not speech and not any('No mapped speech' in w for w in warnings):warnings.append('No mapped speech evidence; uncertain speech is not amplified.')
        update(.8,'Independent final measurements');after=measure(wav,analysis_speech,s.activity_threshold,cancel)
        # Reconcile independent R128 gating with the requested target, only within
        # measured true-peak and total protection headroom. This is uniform gain.
        desired=s.target_lufs-after['integrated_lufs'] if s.loudness and after['integrated_lufs'] is not None else 0
        peak_room=s.true_peak-after['true_peak_db']-.12 if after['true_peak_db'] is not None else 0
        correction=0 if s.method=='No Leveling' else min(desired,peak_room,envelope['uniform_gain_headroom_db'])
        if s.method=='Phrase-Aware Leveling' and envelope['gain_db'] and peak_room>=0:
            correction=max(correction,min(0.,-s.phrase_attenuation_db-min(envelope['gain_db'])))
        if abs(correction)>.05:
            safe=tmp/'safe.wav'
            run(['-v','error','-i',wav,'-af',f'volume={correction}dB','-c:a',{'FLOAT':'pcm_f32le','DOUBLE':'pcm_f64le','PCM_24':'pcm_s24le'}[s.pcm],'-rf64','auto',safe],cancel);os.replace(safe,wav)
            after=measure(wav,analysis_speech,s.activity_threshold,cancel)
        else:correction=0
        comparison=quality_comparison(before,after)
        comparison.update(validation_guard(path,wav,before,after,s,speech,protected,envelope,cancel))
        if any('worsened' in warning for warning in comparison['validation_warnings']):comparison['status']='worsened'
        warnings.extend(comparison['validation_warnings'])
        fallback_record=None
        if comparison['status']=='worsened' or comparison['critical_failures']:
            warnings.append('Quality guard rejected processing: '+', '.join(comparison['critical_failures']+comparison['validation_warnings']))
            if s.fallback=='retain-edited':
                fallback_record=dict(policy=s.fallback,reason=comparison,requested_measurements=after,delivered='Stage 5 audio retained without leveling')
                shutil.copyfile(path,wav)
                envelope=dict(times=[],gain_db=[],final_correction_db=0,label='Explicit fallback: exact Stage 5 audio retained')
                correction=0
                after=measure(wav,analysis_speech,s.activity_threshold,cancel)
                warnings.append('Explicit conservative fallback applied: retained Stage 5 audio; requested processing was rejected by quality guard.')
        if fallback_record is None and s.method!='No Leveling' and after['true_peak_db'] is not None and after['true_peak_db']>s.true_peak+.03:raise ValueError('Final true peak validation failed')
        if fallback_record is None and s.method!='No Leveling' and after['clipped_samples']:raise ValueError('Clipped samples in final output')
        if comparison['critical_failures'] and fallback_record is None:raise ValueError('Critical quality guard failure: '+', '.join(comparison['critical_failures']))
        probe=audio_info(wav)
        if (after['sample_count'],after['sample_rate'],after['channels'])!=(meta.frames,meta.samplerate,meta.channels) or abs(probe['duration']-meta.duration)>1/meta.samplerate:raise ValueError('Timing validation failed')
        if s.loudness and (after['integrated_lufs'] is None or abs(after['integrated_lufs']-s.target_lufs)>.5):warnings.append('Requested integrated loudness not reached within 0.5 LU; speech protection/gain/peak limits or short/silent content take priority.')
        if fingerprint(path)!=source['output_hash']:raise ValueError('Stage 5 input changed during render')
        if any(fingerprint(p)!=h for p,h in metadata_hashes.items()):raise ValueError('Speech/edit metadata changed during render')
        for name in ('timeline','transcript'):shutil.copyfile(source[name+'_path'],tmp/(name+'.json'))
        envelope['final_correction_db']=correction;atomic_json(tmp/'gain.json',envelope)
        manifest=dict(selected_algorithm='No Leveling' if fallback_record else s.method,selection_reasons=['Explicit Stage 5 fallback'] if fallback_record else ['User selected method'],quality_comparison=comparison,fallback=fallback_record,version=1,id=ident,source_id=source['id'],source_hash=source['output_hash'],output_hash=probe['id'],path=str(final/'leveled.wav'),settings=requested_settings,preset=s.preset,engine_version=ENGINE_VERSION,ffmpeg_version=capability['version'],created_at=datetime.now(timezone.utc).isoformat(),render_seconds=time.monotonic()-started,duration=meta.duration,sample_count=meta.frames,sample_rate=meta.samplerate,channels=meta.channels,pcm_format=s.pcm,input_measurements=before,output_measurements=after,normalization_mode=mode,first_pass=first,second_pass_filter=second,filter_chain=chain,speech_evidence=evidence,protected_regions=protected,speech_regions=speech,analysis_speech_regions=analysis_speech,warnings=warnings,timeline_path=str(final/'timeline.json'),transcript_path=str(final/'transcript.json'),gain_path=str(final/'gain.json'),cache_key=key,temporary_preview=preview)
        atomic_json(tmp/'manifest.json',manifest);pre.unlink(missing_ok=True);candidate.unlink(missing_ok=True);check_cancel(cancel);os.rename(tmp,final)
    update(1,'Verified output ready');return manifest


def validation_guard(original, output, before, after, s, speech, protected, envelope, cancel=None):
    """Compare fixed intervals and sample gains, separate failures from warnings."""
    import numpy as np
    import soundfile as sf
    critical=[];warnings=[]
    for key in ('sample_count','sample_rate','channels'):
        if before[key]!=after[key]:critical.append('Timing/configuration changed: '+key)
    passthrough=s.method=='No Leveling'
    if not passthrough and after['clipped_samples']:critical.append('Clipping')
    if not passthrough and after['true_peak_db'] is not None and after['true_peak_db']>s.true_peak+.03:critical.append('True peak ceiling exceeded')
    active=SpeechIndex(speech,s.activity_threshold);blocked=SpeechIndex([(a,b,1) for a,b in protected],.5)
    masks={id(index):(np.asarray(index.starts),np.asarray([b for a,b in index.spans])) for index in (active,blocked)}
    reduced_before=0.;reduced_after=0.;reduced_count=0
    max_gain=-math.inf;noise_gain=-math.inf;reduced_gain=-math.inf
    with sf.SoundFile(original) as a,sf.SoundFile(output) as b:
        if (len(a),a.samplerate,a.channels)==(len(b),b.samplerate,b.channels):
            for pos in range(0,len(a),65536):
                check_cancel(cancel);x=a.read(65536,always_2d=True);y=b.read(len(x),always_2d=True)
                valid=np.abs(x)>1e-7;ratios=np.where(valid,np.abs(y)/np.maximum(np.abs(x),1e-30),0)
                sample_gain=np.max(ratios,axis=1);max_gain=max(max_gain,float(np.max(sample_gain,initial=0)))
                times=(pos+np.arange(len(x)))/a.samplerate
                # Binary search masks keep the analysis O(samples log intervals).
                def mask(index):
                    starts,ends=masks[id(index)]
                    if not len(starts):return np.zeros(len(times),dtype=bool)
                    ids=np.searchsorted(starts,times,side='right')-1
                    return (ids>=0)&(times<ends[np.maximum(0,ids)])
                voiced=mask(active);reduced=mask(blocked)
                reduced_before+=float(np.sum(x[reduced]**2));reduced_after+=float(np.sum(y[reduced]**2));reduced_count+=int(np.sum(reduced))*a.channels
                noise_gain=max(noise_gain,float(np.max(sample_gain[~voiced],initial=0)))
                reduced_gain=max(reduced_gain,float(np.max(sample_gain[reduced],initial=0)))
    maximum=db(max_gain) if max_gain>0 else None;noise=db(noise_gain) if noise_gain>0 else None;reduced=db(reduced_gain) if reduced_gain>0 else None
    if not passthrough:
        if maximum is not None and maximum>s.speech_gain_db+.02:critical.append('Excessive amplification')
        if reduced is not None and reduced>.02 and (s.protect_reduced or s.method=='Phrase-Aware Leveling'):critical.append('Protected reductions amplified')
        if noise is not None and noise>s.noise_gain_db+.02 and s.protect_non_speech:critical.append('Protected non-speech amplified')
    a=before.get('speech_variation_db');b=after.get('speech_variation_db')
    if a is not None and b is not None:
        if b-a>=max(1.,abs(a)*.1):warnings.append('Materially worsened speech variation')
        if a>3 and b<a*.2:warnings.append('Large loss of phrase dynamics; listen for excessive compression')
    for key,label in [('speech_window_variation_db','speech-active window variation'),('speech_loudness_variation_lu','speech loudness variation')]:
        old=before.get(key);new=after.get(key)
        if old is not None and new is not None and new-old>=max(1.,abs(old)*.1):warnings.append('Materially worsened '+label)
    if s.loudness and (after['integrated_lufs'] is None or abs(after['integrated_lufs']-s.target_lufs)>.5):warnings.append('Integrated loudness target unmet; protection takes priority')
    times=envelope.get('times',[]);gains=envelope.get('gain_db',[])
    transition=max((abs(b-a)/max(1e-9,t1-t0) for t0,t1,a,b in zip(times,times[1:],gains,gains[1:]) if a is not None and b is not None),default=0.)
    return dict(reduced_sound_rms_before_db=db(math.sqrt(reduced_before/reduced_count)) if reduced_count else None,reduced_sound_rms_after_db=db(math.sqrt(reduced_after/reduced_count)) if reduced_count else None,critical_failures=critical,validation_warnings=warnings,maximum_applied_gain_db=maximum,non_speech_max_gain_db=noise,reduced_sound_max_gain_db=reduced,max_transition_db_per_second=transition,validation_version=2)


def automatic_render(source,directory,s,vad=None,cancel=None,progress=None,preview=False):
    """Opt-in methods only. Stage 5 is always the final safety fallback."""
    candidates=[];attempts=[]
    for method in dict.fromkeys(s.authorized_methods):
        check_cancel(cancel)
        try:
            item=render(source,directory,replace(s,method=method,authorized_methods=(),fallback='none'),vad,cancel,progress,preview)
            guard=item['quality_comparison'];accepted=not guard['critical_failures'] and guard['status']!='worsened'
            attempts.append(dict(method=method,accepted=accepted,guard=guard,path=item['path']))
            if accepted:candidates.append(item)
        except (ValueError,RuntimeError) as exc:attempts.append(dict(method=method,accepted=False,error=str(exc)))
    if candidates:
        # Warnings first, then phrase variation; no claim of subjective quality.
        chosen=min(candidates,key=lambda m:(len(m['quality_comparison']['validation_warnings']),m['output_measurements'].get('speech_variation_db') if m['output_measurements'].get('speech_variation_db') is not None else math.inf))
    else:chosen=render(source,directory,replace(s,method='No Leveling',authorized_methods=(),fallback='none'),vad,cancel,progress,preview)
    chosen['settings']=asdict(s);chosen['selection_attempts']=attempts
    chosen['selection_reasons']=['Explicit authorized methods evaluated on identical speech intervals; critical failures and worsened variation rejected; warnings then phrase variation ranked.' if candidates else 'No authorized candidate passed; exact Stage 5 fallback.']
    # Never cache automatic previews as a single-method candidate.
    chosen['cache_key']=digest([chosen['cache_key'],asdict(s)])
    atomic_json(Path(chosen['path']).with_name('manifest.json'),chosen)
    return chosen


def analysis_regions(source,speech,protected,threshold=.5):
    """Fixed analysis mask: VAD intersect words, minus approved reductions."""
    from .pauses import union
    from bisect import bisect_left
    spans=SpeechIndex(speech,threshold).spans
    words=timed_words(json.loads(Path(source['transcript_path']).read_text()).get('words',[]))
    if words:
        wordspans=union([[w['start'],w['end']] for w in words if w['end']>w['start']]);intersections=[];j=0
        for a,b in spans:
            while j<len(wordspans) and wordspans[j][1]<=a:j+=1
            k=j
            while k<len(wordspans) and wordspans[k][0]<b:
                c,d=wordspans[k];intersections.append((max(a,c),min(b,d)));k+=1
        spans=intersections
    blocked=union(protected);ends=[b for a,b in blocked];result=[]
    for a,b in spans:
        cursor=a;k=bisect_left(ends,a)
        while k<len(blocked) and blocked[k][0]<b:
            c,d=blocked[k]
            if c>cursor:result.append((cursor,min(c,b),1))
            cursor=max(cursor,d);k+=1
        if cursor<b:result.append((cursor,b,1))
    return result


def write_uniform(original,path,s,before,speech,protected,cancel=None):
    """Loudness-only uses one constant gain, with protection taking priority."""
    import soundfile as sf
    bound=s.speech_gain_db
    index=SpeechIndex(speech,s.activity_threshold)
    if s.protect_non_speech and index.integral(before['duration'])<before['duration']-1/before['sample_rate']:bound=min(bound,s.noise_gain_db)
    if protected and s.protect_reduced:bound=min(bound,0.)
    if before['true_peak_db'] is not None:bound=min(bound,s.true_peak-before['true_peak_db']-.12)
    desired=s.target_lufs-before['integrated_lufs'] if s.loudness and before['integrated_lufs'] is not None else 0.
    gain=min(desired,bound)
    with sf.SoundFile(original) as audio,sf.SoundFile(path,'w',samplerate=audio.samplerate,channels=audio.channels,subtype=s.pcm,format='RF64') as out:
        for block in audio.blocks(blocksize=65536,always_2d=True,dtype='float64'):
            check_cancel(cancel);out.write(block*amp(gain))
    return dict(times=[0.,before['duration']],gain_db=[gain,gain],protected=[],uniform_gain_headroom_db=bound-gain,label='Uniform loudness gain; speech protection and true peak take priority')
