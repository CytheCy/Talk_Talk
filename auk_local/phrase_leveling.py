"""Conservative phrase gains on the unchanged Stage 5 sample timeline.

No inference or resynthesis. Word timing refines VAD; punctuation needs a pause.
The 10 ms envelope is metadata-sized; audio is streamed in bounded blocks.
"""
from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from .cancellation import check_cancel


def phrase_spans(speech, words, threshold=.5):
    from .pauses import union
    from .leveling import timed_words
    spans=union([[a,b] for a,b,p in speech if p>=threshold and b>a])
    # Word ends are acoustic candidates only when followed by an actual gap.
    cuts=[]
    ordered=sorted(timed_words(words),key=lambda w:w['start'])
    for left,right in zip(ordered,ordered[1:]):
        gap=right['start']-left['end']
        if gap>=.35 or (gap>=.12 and str(left.get('text','')).rstrip().endswith(('.', '?', '!', ';', ':'))):
            cuts.append((left['end']+right['start'])/2)
    groups=[]
    for a,b in spans:
        if groups and a-groups[-1][1]<.35 and bisect_left(cuts,groups[-1][1])==bisect_right(cuts,a):groups[-1][1]=b
        else:groups.append([a,b])
    result=[]
    for a,b in groups:
        points=[a]+cuts[bisect_right(cuts,a):bisect_left(cuts,b)]+[b]
        result.extend(zip(points,points[1:]))
    return result


def write_phrases(source, path, settings, speech, protected, cancel=None, loudness_timeline=()):
    from .leveling import SpeechIndex, amp, db, timed_words
    s=settings
    momentary_times=[row[0] for row in loudness_timeline]
    words=timed_words(json.loads(Path(source['transcript_path']).read_text()).get('words',[]))
    phrases=phrase_spans(speech,words,s.activity_threshold)
    vad=SpeechIndex(speech,s.activity_threshold)
    word_index=SpeechIndex([(w['start'],w['end'],1) for w in words],.5)
    blocked=SpeechIndex([(a,b,1) for a,b in protected]+[(w['start'],w['end'],1) for w in words if w.get('uncertain') or w.get('requires_edit_review')],.5)
    times=[];powers=[];peaks=[];eligible=[];caps=[]
    with sf.SoundFile(source['path']) as audio:
        rate=audio.samplerate;frames=len(audio);channels=audio.channels;step=max(1,round(rate*.01))
        for pos in range(0,frames,step):
            check_cancel(cancel);x=audio.read(step,always_2d=True,dtype='float64')
            if not np.isfinite(x).all():raise ValueError('Non-finite input samples')
            a=pos/rate;b=(pos+len(x))/rate;t=(a+b)/2
            active=vad.fraction(a,b)>=.8 and (not words or word_index.fraction(a,b)>=.8)
            reduced=blocked.fraction(a-s.boundary_ms/1000,b+s.boundary_ms/1000)>0
            peak=float(np.max(np.abs(x),initial=0));power=float(np.mean(x*x))
            cap=min(s.phrase_amplification_db,s.speech_gain_db)
            if not active:cap=min(cap,s.noise_gain_db if not s.protect_non_speech else 0)
            # Approved reductions are protected regardless of experimental controls.
            if reduced:cap=min(cap,0)
            if peak:cap=min(cap,s.true_peak-.6-20*math.log10(peak))
            times.append(t);powers.append(power);peaks.append(peak);eligible.append(active and not reduced);caps.append(cap)
        times=np.asarray(times);powers=np.asarray(powers);eligible=np.asarray(eligible);caps=np.asarray(caps)
        gains=np.zeros(len(times));records=[]
        for a,b in phrases:
            lo=int(np.searchsorted(times,a));hi=int(np.searchsorted(times,b));mask=eligible[lo:hi]
            values=powers[lo:hi][mask];values=values[values>amp(-65)**2]
            # Trim energy outliers (consonant transients / near-silence) without
            # altering the waveform or internal phrase dynamics.
            if len(values):
                low,high=np.percentile(values,[15,85]);trim=values[(values>=low)&(values<=high)]
                level=10*math.log10(float(np.mean(trim if len(trim) else values)))
            else:level=None
            active_seconds=len(values)*step/rate
            gain=0.
            if level is not None and active_seconds>=s.minimum_phrase_seconds and level>=-45:
                gain=(s.target_speech_db-level)*(1-s.natural_emphasis)
                gain=max(-s.phrase_attenuation_db,min(s.phrase_amplification_db,s.speech_gain_db,gain))
            # Quiet / whispered / uncertain short fragments are never boosted.
            elif level is not None:
                gain=max(-s.phrase_attenuation_db,min(0.,(s.target_speech_db-level)*(1-s.natural_emphasis)))
                caps[lo:hi]=np.minimum(caps[lo:hi],0)
            if hi>lo:gain=min(gain,float(np.min(caps[lo:hi][eligible[lo:hi]]))) if np.any(eligible[lo:hi]) else min(gain,0.)
            gains[lo:hi]=gain
            momentary=[m for t,m,_ in loudness_timeline[bisect_left(momentary_times,a+.4):bisect_right(momentary_times,b)] if m is not None and vad.fraction(t-.4,t)>=.95 and (not words or word_index.fraction(t-.4,t)>=.95) and blocked.fraction(t-.4,t)==0]
            records.append(dict(start=a,end=b,speech_rms_db=level,active_seconds=active_seconds,gain_db=gain,weighted_loudness=float(np.median(momentary)) if momentary else None,weighted_loudness_method='Median complete speech-active EBU R128 momentary LUFS; null for insufficient coverage'))
        # A fixed target must not raise ordinary phrases while uncertain quiet
        # phrases stay unboosted. Use a robust attainable quiet-speech reference.
        attainable=[r['speech_rms_db']+(min(s.phrase_amplification_db,s.speech_gain_db) if r['active_seconds']>=s.minimum_phrase_seconds and r['speech_rms_db']>=-45 else 0) for r in records if r['speech_rms_db'] is not None and r['speech_rms_db']>-60 and r['active_seconds']>=.1]
        reference=min(s.target_speech_db,float(np.percentile(attainable,25))) if len(attainable)>=2 else s.target_speech_db
        for record in records:
            level=record['speech_rms_db']
            if level is None:continue
            gain=max(-s.phrase_attenuation_db,(reference-level)*(1-s.natural_emphasis))
            gain=min(record['gain_db'],gain)
            lo=np.searchsorted(times,record['start']);hi=np.searchsorted(times,record['end'])
            gains[lo:hi]=gain;record['gain_db']=gain;record['effective_target_db']=reference
        # Interpolate across pauses only; the gain inside a phrase stays constant.
        for left,right in zip(records,records[1:]):
            lo=np.searchsorted(times,left['end']);hi=np.searchsorted(times,right['start'])
            if hi>lo:gains[lo:hi]=np.linspace(left['gain_db'],right['gain_db'],hi-lo)
        # Expand caps before interpolation, then anticipate their transitions.
        width=max(1,round(s.transition_seconds*rate/step));safe=caps.copy()
        for shift in range(1,min(width+1,len(caps))):
            safe[shift:]=np.minimum(safe[shift:],caps[:-shift]);safe[:-shift]=np.minimum(safe[:-shift],caps[shift:])
        gains=np.minimum(gains,safe)
        slew=max(1.,s.phrase_amplification_db+s.phrase_attenuation_db)/width
        for i in range(1,len(gains)):gains[i]=min(gains[i],gains[i-1]+slew)
        for i in range(len(gains)-2,-1,-1):gains[i]=min(gains[i],gains[i+1]+slew)
        audio.seek(0)
        with sf.SoundFile(path,'w',samplerate=rate,channels=channels,subtype=s.pcm,format='RF64') as out:
            for pos in range(0,frames,65536):
                check_cancel(cancel);x=audio.read(65536,always_2d=True)
                env=10**(np.interp((pos+np.arange(len(x)))/rate,times,gains)/20)
                out.write(x*env[:,None])
    return dict(times=times.tolist(),gain_db=gains.tolist(),protected=(~eligible).tolist(),phrases=records,uniform_gain_headroom_db=float(np.min(safe-gains)) if len(gains) else 0,label='Phrase-Aware Leveling: linked scalar gain; no compression or resynthesis',max_transition_db_per_second=float(np.max(np.abs(np.diff(gains)),initial=0)*rate/step))
