"""Stage 5 source-sample plans. Half-open intervals; Decimal half-up rounding.

Removal unions retain every contributor. Keep conflicts block all destructive
operations. Gains use the minimum envelope, never multiplication. Pause targets
are recomputed after removals, excluding protected speech and its margin.
Compilation never mutates upstream decisions. Exclusion is a separate override.
"""
from dataclasses import dataclass, asdict
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from .pipeline import Event, fingerprint
from .pauses import union, subtract

ENGINE_VERSION = '1.0'

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def sample(t, rate):
    if not math.isfinite(t) or t < 0: raise ValueError('Invalid timestamp')
    return int((Decimal(str(t))*rate).quantize(Decimal('1'),rounding=ROUND_HALF_UP))

@dataclass
class RenderSettings:
    crossfade_ms: float = 10
    fade_in_ms: float = 3
    fade_out_ms: float = 3
    gain_transition_ms: float = 5
    speech_margin_ms: float = 30
    zero_crossing: bool = False
    curve: str = 'linear'
    preset: str = 'Standard'

    def validate(self):
        for k,v in asdict(self).items():
            if k.endswith('_ms') and (not math.isfinite(v) or not 0<=v<=(50 if k=='crossfade_ms' else 1000)):
                raise ValueError('Invalid transition setting')
        if self.curve not in ('linear','equal-power') or self.preset not in ('Standard','Conservative','Custom'):
            raise ValueError('Invalid rendering preset or curve')

def inputs_signature(data, settings, overrides):
    return digest([data.get('stages',{}).get('noise',{}).get('audio'),
        [data.get(k,[]) for k in ('events','filler_events','pause_events')],
        data.get('transcript'),data.get('vad'),settings,overrides,ENGINE_VERSION])

def included_in_edit(event, preset, excluded):
    if not event.enabled or event.requires_review or event.id in excluded:
        return False
    if preset == 'Conservative' and event.speech_overlap and not event.manually_modified:
        return False
    return event.review_status == 'approved' or (
        event.stage == 'unwanted' and event.manually_modified and event.review_status != 'rejected')


def compile_plan(source, events, transcript=None, vad=None, settings=None, excluded=()):
    settings=settings or RenderSettings();settings.validate()
    if fingerprint(source['path'])!=source['id']:raise ValueError('Source identity changed')
    rate=source['sample_rate'];n=sample(source['duration'],rate)
    rows=[];ids=set();conflicts=[]
    for raw in sorted(events,key=lambda e:(e['start'],e['end'],e['stage'],e['id'])):
        e=Event(**raw);e.validate(source)
        if e.id in ids: raise ValueError('Duplicate master event identifier')
        ids.add(e.id)
        active=included_in_edit(e, settings.preset, excluded)
        a,b=sample(e.start,rate),sample(e.end,rate)
        if b<=a: raise ValueError('Event rounds to an empty interval')
        rows.append(dict(event=raw,start=a,end=b,included=active))
    active=[r for r in rows if r['included']]
    cuts=[]
    def overlap(a,b,c,d):return a<d and c<b
    def conflict(kind,a,b,origins):
        conflicts.append(dict(kind=kind,start=a,end=b,event_ids=sorted(set(origins)),destructive=True))
    keeps=[r for r in active if r['event']['action']=='Keep']
    for r in active:
        if r['event']['action']=='Remove': cuts.append([r['start'],r['end']])
    cuts=union(cuts)
    removed_word_ids={w for r in active if r['event']['action']=='Remove' for w in r['event']['word_ids']}
    words=(transcript or {}).get('words',[])
    if transcript:
        from .transcription import validate_transcript
        validate_transcript(transcript,source)
    margin=sample(settings.speech_margin_ms/1000,rate)
    protected=[[max(0,sample(w['start'],rate)-margin),min(n,sample(w['end'],rate)+margin)] for w in words if w['id'] not in removed_word_ids]
    if vad:
        if vad['source_id']!=source['id']:raise ValueError('Stale speech evidence')
        from .pauses import speech_intervals
        # Explicit word/sound removals remain authorized; pause cuts cannot consume speech.
        protected+= [[max(0,sample(a,rate)-margin),min(n,sample(b,rate)+margin)] for a,b in speech_intervals(vad)]
    protected=union(protected)
    for r in active:
        e=r['event'];a,b=r['start'],r['end']
        if e['action']=='Shorten Pause':
            if e.get('boundary_info',{}).get('stale'):raise ValueError('Stale pause decision')
            need=max(0,b-a-sum(y-x for x,y in cuts if a<=x and y<=b)-sum(max(0,min(b,y)-max(a,x)) for x,y in cuts if not(a<=x and y<=b))-sample(e['target_duration'],rate))
            available=subtract([[a,b]],union(cuts+protected+[[k['start'],k['end']] for k in keeps]))
            for x,y in sorted(available,key=lambda z:(-(z[1]-z[0]),z[0])):
                take=min(need,y-x);left=x+(y-x-take)//2
                if take:cuts=union(cuts+[[left,left+take]]);need-=take
            if need:conflict('Protected speech prevents requested pause target',a,b,[e['id']])
    for r in active:
        e=r['event'];a,b=r['start'],r['end']
        if e['action']!='Keep':
            spans=([ [a,b] ] if e['action']!='Shorten Pause' else [[max(a,x),min(b,y)] for x,y in cuts if overlap(a,b,x,y)])
            for k in keeps:
                if any(overlap(x,y,k['start'],k['end']) for x,y in spans):conflict('Explicit Keep conflicts with edit',a,b,[e['id'],k['event']['id']])
        if e['action']=='Remove':
            for w in words:
                x,y=sample(w['start'],rate),sample(w['end'],rate)
                if overlap(a,b,x,y) and w['id'] not in removed_word_ids:
                    conflict('Removal intersects unassociated transcript word',a,b,[e['id']])
    for r in active:
        if r['event']['action']!='Remove' or not r['event']['manually_modified']:continue
        for other in active:
            if other['event']['action']=='Silence' and other['event']['manually_modified'] and overlap(r['start'],r['end'],other['start'],other['end']):
                conflict('Manual removal conflicts with duration-preserving silence',max(r['start'],other['start']),min(r['end'],other['end']),[r['event']['id'],other['event']['id']])
    # Manual conflicting gain/silence decisions require an explicit plan exclusion.
    gains=[r for r in active if r['event']['action'] in ('Silence','Reduce Volume')]
    for i,r in enumerate(gains):
        for other in gains[i+1:]:
            if other['start']>=r['end']:break
            e,f=r['event'],other['event']
            if e['manually_modified'] and f['manually_modified'] and (e['action'],e['gain_db'])!=(f['action'],f['gain_db']) and subtract([[max(r['start'],other['start']),min(r['end'],other['end'])]],cuts):
                conflict('Conflicting manual gain decisions',r['start'],other['end'],[e['id'],f['id']])
    operations=[]
    for a,b in cuts:
        provenance=[r['event']['id'] for r in active if r['event']['action'] in ('Remove','Shorten Pause') and overlap(a,b,r['start'],r['end'])]
        operations.append(dict(action='Remove',start=a,end=b,event_ids=provenance))
    for r in gains:
        for a,b in subtract([[r['start'],r['end']]],cuts):
            operations.append(dict(action=r['event']['action'],start=a,end=b,gain_db=r['event']['gain_db'],event_ids=[r['event']['id']]))
    retained=subtract([[0,n]],cuts)
    if not retained:conflict('Empty output is forbidden',0,n,[r['event']['id'] for r in active])
    # Crossfade windows stay wholly outside protected speech/Keep and are <= half
    # each retained segment, so adjacent junctions cannot consume each other.
    safety=union(protected+[[k['start'],k['end']] for k in keeps])
    segments=[];out=0
    # Inspect only bounded junction windows. Silent joins need no overlap.
    import soundfile as sf
    import numpy as np
    junction_audio=sf.SoundFile(source['path'])
    if len(junction_audio)!=n or junction_audio.samplerate!=rate or junction_audio.channels!=source['channels']:
        junction_audio.close();raise ValueError('Source sample metadata mismatch')
    for i,(a,b) in enumerate(retained):
        fade=0
        if i:
            left=retained[i-1];fade=min(sample(settings.crossfade_ms/1000,rate),(left[1]-left[0])//2,(b-a)//2)
            for x,y in safety:
                if x<left[1] and y>left[1]-fade:fade=min(fade,max(0,left[1]-y))
                if y>a and x<a+fade:fade=min(fade,max(0,x-a))
        if fade:
            junction_audio.seek(left[1]-fade);l=junction_audio.read(fade,dtype='float32',always_2d=True)
            junction_audio.seek(a);r=junction_audio.read(fade,dtype='float32',always_2d=True)
            if max(float(np.max(np.abs(l))),float(np.max(np.abs(r))))<1e-7:fade=0
            elif settings.zero_crossing:
                # Adjust the transition-window boundary inward by at most 1 ms;
                # removal boundaries and protected samples never move outward.
                choices=range(max(1,fade-sample(.001,rate)),fade+1)
                fade=min(choices,key=lambda k:float(np.max(np.abs(l[-k])))+float(np.max(np.abs(r[k-1]))))
        out-=fade
        segments.append(dict(source_start=a,source_end=b,output_start=out,output_end=out+b-a,crossfade=fade))
        out+=b-a
    junction_audio.close()
    boundary_fades=[]
    for i,s in enumerate(segments):
        a,b=s['source_start'],s['source_end']
        if (i==0 and a>0) or (i>0 and not s['crossfade']):
            size=min(sample(settings.fade_in_ms/1000,rate),(b-a)//2)
            for x,y in safety:
                if y>a and x<a+size:size=min(size,max(0,x-a))
            if size:boundary_fades.append(dict(start=a,end=a+size,direction='in'))
        if (i==len(segments)-1 and b<n) or (i+1<len(segments) and not segments[i+1]['crossfade']):
            size=min(sample(settings.fade_out_ms/1000,rate),(b-a)//2)
            for x,y in safety:
                if x<b and y>b-size:size=min(size,max(0,b-y))
            if size:boundary_fades.append(dict(start=b-size,end=b,direction='out'))
    plan=dict(version=1,engine_version=ENGINE_VERSION,source=source,settings=asdict(settings),rows=rows,operations=sorted(operations,key=lambda r:(r['start'],r['end'],r['action'])),conflicts=conflicts,removed=cuts,protected=safety,boundary_fades=boundary_fades,segments=segments,source_samples=n,output_samples=out,valid=not conflicts)
    plan['hash']=digest(plan)
    return plan

class Timeline:
    def __init__(self,plan):self.plan=plan;self.rate=plan['source']['sample_rate']
    @classmethod
    def from_dict(cls,data):
        if data.get('version')!=1:raise ValueError('Unsupported timeline version')
        return cls(dict(source=dict(id=data['source_id'],sample_rate=data['sample_rate']),segments=data['segments'],removed=data['removed'],source_samples=data['source_samples'],output_samples=data['output_samples']))
    def source_to_output(self,pos):
        return [s['output_start']+pos-s['source_start'] for s in self.plan['segments'] if s['source_start']<=pos<s['source_end']]
    def output_to_source(self,pos):
        return [s['source_start']+pos-s['output_start'] for s in self.plan['segments'] if s['output_start']<=pos<s['output_end']]
    def source_time(self,t):return [p/self.rate for p in self.source_to_output(sample(t,self.rate))]
    def output_time(self,t):return [p/self.rate for p in self.output_to_source(sample(t,self.rate))]
    def export(self):
        return dict(version=1,source_id=self.plan['source']['id'],sample_rate=self.rate,source_samples=self.plan['source_samples'],output_samples=self.plan['output_samples'],removed=self.plan['removed'],segments=self.plan['segments'],junctions=[dict(output_start=s['output_start'],crossfade=s['crossfade']) for s in self.plan['segments'][1:]])
    def map_interval(self,a,b):
        result=[]
        for s in self.plan['segments']:
            x,y=max(a,s['source_start']),min(b,s['source_end'])
            if x<y:result.append([s['output_start']+x-s['source_start'],s['output_start']+y-s['source_start']])
        return result

def derive_transcript(plan,transcript):
    timeline=Timeline(plan);words=[];removed=[]
    justified={w for r in plan['rows'] if r['included'] and r['event']['action']=='Remove' for w in r['event']['word_ids']}
    for w in (transcript or {}).get('words',[]):
        a,b=sample(w['start'],timeline.rate),sample(w['end'],timeline.rate);spans=timeline.map_interval(a,b)
        if not spans and w['id'] in justified:removed.append(w['id']);continue
        covered=sum(y-x for x,y in spans)
        ambiguous=any(x<s['output_start']+s['crossfade'] and s['output_start']<y for x,y in spans for s in plan['segments'] if s['crossfade'])
        words.append(dict(**{k:v for k,v in w.items() if k not in ('start','end')},start=spans[0][0]/timeline.rate if spans else None,end=spans[-1][1]/timeline.rate if spans else None,source_start=w['start'],source_end=w['end'],output_intervals=[[x/timeline.rate,y/timeline.rate] for x,y in spans],output_start=spans[0][0]/timeline.rate if spans else None,output_end=spans[-1][1]/timeline.rate if spans else None,requires_edit_review=covered!=b-a or ambiguous))
    return dict(version=1,source_id=plan['source']['id'],plan_hash=plan['hash'],words=words,removed_word_ids=removed)
