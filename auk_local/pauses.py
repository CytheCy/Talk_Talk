"""Conservative pause rules in unchanged source coordinates; no audio mutations."""
from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from .pipeline import Event

CATEGORIES = ('Beginning of recording','Between words','Between clauses','Between sentences',
              'Between paragraphs','End of recording','Unclassified pause')
DEFAULTS = dict(zip(CATEGORIES, (.3,.5,.7,1.,1.5,.5,1.)))

@dataclass
class PauseSettings:
    maximums: dict = field(default_factory=lambda: dict(DEFAULTS))
    categories: list = field(default_factory=lambda: list(CATEGORIES))
    minimum_duration: float = .25
    minimum_retained: float = .15
    minimum_savings: float = .1
    threshold: float = .5
    padding: float = .12
    protect_speech: bool = True
    auto_select: bool = False
    require_review: bool = True
    energy_limit: float = .015

    def validate(self):
        for v in [*self.maximums.values(), self.minimum_duration,self.minimum_retained,self.minimum_savings,self.padding,self.energy_limit]:
            if not isinstance(v,(int,float)) or not math.isfinite(v) or v < 0: raise ValueError('Invalid pause setting')
        if not .05 <= self.threshold <= .95 or set(self.maximums)!=set(CATEGORIES) or not set(self.categories)<=set(CATEGORIES):
            raise ValueError('Invalid VAD threshold or pause categories')


def presets():
    standard=asdict(PauseSettings())
    natural={**standard,'maximums':{k:v*1.5 for k,v in DEFAULTS.items()},'minimum_savings':.2,'padding':.18}
    tight={**standard,'maximums':{k:max(.2,v*.7) for k,v in DEFAULTS.items()},'padding':.1}
    return {'Natural Narration':natural,'Standard':standard,'Tight Podcast':tight}


def union(intervals):
    result=[]
    for a,b in sorted(intervals):
        if b<=a: continue
        if result and a<=result[-1][1]+1e-8: result[-1][1]=max(b,result[-1][1])
        else: result.append([a,b])
    return result


def subtract(intervals, cuts):
    cuts=union(cuts);out=[]
    for a,b in intervals:
        for c,d in cuts:
            if d<=a:continue
            if c>=b:break
            if c>a:out.append([a,min(b,c)])
            a=max(a,d)
            if a>=b:break
        if a<b:out.append([a,b])
    return out


def length(intervals):return sum(b-a for a,b in union(intervals))

def approved(events):
    return [e for e in events if e.get('enabled') and (e.get('review_status')=='approved' or e.get('stage','unwanted')=='unwanted' and e.get('manually_modified')) and e.get('action')=='Remove']


def speech_intervals(vad, threshold=.5):
    # Hysteresis keeps low-scoring trailing syllables attached to speech. No minimum
    # speech length filter: even one quiet frame remains protected.
    spans=[];start=None;last=None
    for frame in vad['frames']:
        a,b,p=frame[:3]
        if p>=threshold and start is None:start=a
        if start is not None:
            if p>=max(.01,threshold-.15):last=b
            elif a-(last or a)>=.096:
                spans.append([start,last]);start=last=None
    if start is not None:spans.append([start,last])
    return union(spans)


def valid_words(transcript,duration):
    result=[];invalid=False
    for w in (transcript or {}).get('words',[]):
        try:
            a,b=float(w['start']),float(w['end'])
            if not math.isfinite(a+b) or not 0<=a<b<=duration:raise ValueError()
            result.append({**w,'start':a,'end':b})
        except (ValueError,TypeError,KeyError):invalid=True
    return sorted(result,key=lambda w:w['start']),invalid


def classify(a,b,words,duration):
    before=[w for w in words if w['end']<=a+1e-6]
    after=[w for w in words if w['start']>=b-1e-6]
    if a<=1e-6:return CATEGORIES[0]
    if b>=duration-1e-6:return CATEGORIES[5]
    if not before or not after:return CATEGORIES[6]
    left,right=before[-1],after[0]
    if left.get('paragraph_id') is not None and right.get('paragraph_id') is not None and left['paragraph_id']!=right['paragraph_id']:return CATEGORIES[4]
    text=left.get('text','').strip().rstrip('\"\'”’')
    if text.endswith(('.', '?','!')):return CATEGORIES[3]
    if text.endswith((',', ';',':','—')):return CATEGORIES[2]
    return CATEGORIES[1]


def dependencies_signature(transcript,upstream):
    return hashlib.sha256(json.dumps([transcript,upstream],sort_keys=True).encode()).hexdigest()


def propose(event,settings,upstream=()):
    duration=event.end-event.start
    event.original_duration=duration
    target=min(duration,max(settings.minimum_retained,event.target_duration if event.target_duration is not None else settings.maximums[event.category]))
    event.target_duration=target
    event.boundary_info['effective_duration']=duration-length([[max(event.start,e['start']),min(event.end,e['end'])] for e in approved(upstream)])
    # Center the cut while leaving protected boundary audio. Never consume the
    # upstream removals a second time; distribute cuts across surviving interior.
    available=subtract([[event.start+settings.padding,event.end-settings.padding]],
                       [[e['start'],e['end']] for e in approved(upstream)])
    effective=duration-length([[max(event.start,e['start']),min(event.end,e['end'])] for e in approved(upstream)])
    remove=max(0,effective-target)
    event.removal_intervals=[]
    for a,b in sorted(available,key=lambda x:x[1]-x[0],reverse=True):
        n=min(remove,b-a)
        if n>0:
            mid=(a+b)/2;event.removal_intervals.append([mid-n/2,mid+n/2]);remove-=n
    event.estimated_savings=length(event.removal_intervals)
    if event.estimated_savings<settings.minimum_savings or event.action=='Keep':
        event.removal_intervals=[];event.estimated_savings=0.;event.enabled=False
    event.target_duration=round(max(0,effective-event.estimated_savings),9)
    return event


def detect(vad,source,settings=None,transcript=None,upstream=(),previous=()):
    settings=settings or PauseSettings();settings.validate()
    if vad['source_id']!=source['id']:raise ValueError('Stale speech activity cache')
    duration=source['duration'];words,invalid=valid_words(transcript,duration)
    speech=speech_intervals(vad,settings.threshold)
    removals=approved(upstream);cuts=[[e['start'],e['end']] for e in removals]
    padded=lambda spans:[[max(0,a-settings.padding),min(duration,b+settings.padding)] for a,b in spans]
    word_spans=[[w['start'],w['end']] for w in words]
    # Approved word/sound removals can bridge pauses, but remain explicit dependencies.
    protected=union(padded(subtract(speech,cuts))+padded(subtract(word_spans,cuts)))
    gaps=subtract([[0,duration]],protected)
    old={e.id:e for e in previous};result=[]
    frame_starts=[f[0] for f in vad['frames']]
    missing=subtract(word_spans,speech)
    signature=dependencies_signature(transcript,upstream)
    for a,b in gaps:
        if b-a<settings.minimum_duration:continue
        category=classify(a,b,words,duration)
        if category not in settings.categories:continue
        nearby=[e for e in upstream if a<e['end'] and e['start']<b]
        deps=[e['id'] for e in nearby]
        disagreement=any(a-settings.padding*2<y and x<b+settings.padding*2 for x,y in missing)
        energetic=any(a<f[1] and f[0]<b and len(f)>3 and f[3]>settings.energy_limit for f in vad['frames'][max(0,bisect_left(frame_starts,a)-1):bisect_right(frame_starts,b)])
        ambiguous=not settings.protect_speech or not words or invalid or any(w.get('uncertain') or w.get('alignment_confidence',1) is not None and w.get('alignment_confidence',1)<.5 for w in words if a-settings.padding*2<=w['end']<=b+settings.padding*2 or a-settings.padding*2<=w['start']<=b+settings.padding*2) or disagreement or energetic or bool(nearby) or category==CATEGORIES[6]
        identifier=hashlib.sha256(f"{source['id']}:pause:{a:.4f}:{b:.4f}".encode()).hexdigest()[:32]
        e=Event(source['id'],category,a,b,id=identifier,stage='pauses',model='Silero VAD',model_version=vad['model_version'],
            method='vad+transcript+energy+upstream',action='Shorten Pause',target_duration=settings.maximums[category],
            requires_review=ambiguous,enabled=settings.auto_select and (not ambiguous or not settings.require_review),review_status='pending' if ambiguous else 'approved',
            dependencies=deps,conflicts=[e['id'] for e in nearby if e.get('enabled') and e.get('action')!='Remove'],boundary_info={'status':'Review' if ambiguous else 'Protected','transcript':bool(words),
            'energy_or_sound':energetic or bool(nearby),'dependency_signature':signature})
        manual=next((e for e in previous if e.manually_modified and a-1e-6<=e.start<e.end<=b+1e-6),None)
        if manual is not None and identifier not in old:
            old[identifier]=manual
        if identifier in old and old[identifier].manually_modified:
            e=old[identifier];changed_dependencies=e.dependencies!=deps;e.dependencies=deps
            e.enabled=e.boundary_info.pop('previous_enabled',e.enabled);e.boundary_info.pop('stale',None)
            if changed_dependencies or ambiguous and e.review_status!='approved':e.requires_review=True;e.enabled=False
        if not a-1e-6 <= e.start < e.end <= b+1e-6:
            e.original_duration=e.end-e.start;e.target_duration=min(e.target_duration,e.original_duration)
            e.enabled=False;e.requires_review=True;e.boundary_info['status']='Boundary conflict'
            e.removal_intervals=[];e.estimated_savings=0
            result.append(e)
        else:
            result.append(propose(e,settings,upstream))
    # Manual bounds survive only when still wholly in a protected gap.
    for e in previous:
        if e.manually_modified and e.id not in {x.id for x in result}:
            safe=any(a-1e-6<=e.start<e.end<=b+1e-6 for a,b in gaps)
            if not safe:
                e.original_duration=e.end-e.start;e.target_duration=min(e.target_duration,e.original_duration)
                e.enabled=False;e.requires_review=True;e.boundary_info['status']='Boundary conflict';e.removal_intervals=[];e.estimated_savings=0
            else:
                e.enabled=e.boundary_info.pop('previous_enabled',e.enabled);e.boundary_info.pop('stale',None);propose(e,settings,upstream)
            result.append(e)
    return result


def summary(source,events,upstream=()):
    selected=[e for e in events if e.enabled and e.action=='Shorten Pause']
    cuts=[i for e in selected for i in e.removal_intervals]
    prior=[[e['start'],e['end']] for e in approved(upstream)]
    savings=length(subtract(cuts,prior));combined=length(cuts+prior)
    durations=[e.end-e.start for e in events]
    all_spans=[(e.start,e.end) for e in selected]+[(e['start'],e['end']) for e in upstream if e.get('enabled') and e.get('action')!='Keep']
    return dict(original_duration=source['duration'],detected=len(events),selected=len(selected),
        detected_duration=length([[e.start,e.end] for e in events]),retained_duration=length([[e.start,e.end] for e in events])-savings,pause_savings=savings,
        combined_savings=combined,estimated_duration=source['duration']-savings,
        combined_estimated_duration=source['duration']-combined,average=sum(durations)/max(1,len(events)),
        longest=max(durations,default=0),ambiguous=sum(e.requires_review for e in events),
        overlapping=sum(a<d and c<b for n,(a,b) in enumerate(all_spans) for c,d in all_spans[n+1:]))
