"""Reproducible real evidence, listening samples and two-hour repeated fixture.

Real model outputs must already exist under artifacts/stage5. The stress fixture
repeats existing speech and is explicitly not genuine long-form narration.
"""
import json
import sys
import resource
from pathlib import Path
from dataclasses import asdict
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
from auk_local.pipeline import audio_info,atomic_json,fingerprint,Pipeline,Event
from auk_local.edit_plan import compile_plan,RenderSettings,derive_transcript
from auk_local.audio_editing import render
from auk_local.pauses import detect,PauseSettings
from auk_local.fillers import detect as fillers,default_dictionary,FillerSettings
root=Path(__file__).resolve().parents[1];out=root/'artifacts/stage5'
def load(name):return json.loads((out/name).read_text())
def main():
    source=audio_info(out/'denoised.wav');original=root/'artifacts/reference/input-5s.wav';original_hash=fingerprint(original)
    transcript=load('transcript.json');vad=load('vad.json');sounds=load('unwanted.json')['events']
    f=fillers(transcript,source,default_dictionary(),FillerSettings())
    pauses=detect(vad,source,PauseSettings(),transcript,sounds+[asdict(e) for e in f])
    # Explicit test-harness approvals, not claims of human review or sound quality.
    chosen=[]
    for e in pauses:
        if e.estimated_savings>0:
            e.enabled=True;e.review_status='approved';e.requires_review=False;e.manually_modified=True;chosen.append(asdict(e))
    plan=compile_plan(source,sounds+[asdict(e) for e in f]+chosen,transcript,vad)
    atomic_json(out/'real-plan.json',plan)
    manifest=render(plan,out/'real-output',transcript)
    p=Pipeline(out/'verified-pipeline.json');p.denoised(source);p.set_transcript(transcript)
    p.set_events([Event(**e) for e in sounds],source['id']);p.set_events(f,source['id'],'fillers');p.set_events([Event(**e) for e in chosen],source['id'],'pauses')
    p.data['editing_plan']=plan;p.data['stages']['editing']=dict(status='complete',output=manifest);p.save()
    assert p.leveling_input==manifest
    # Real speech contains no detected filler/cough/breath; supply clearly labeled
    # synthetic tone bursts for deterministic manual listening of every action.
    rate=24000;time=np.arange(rate*8)/rate
    audio=(.18*np.sin(2*np.pi*220*time)).astype('float32');audio[rate*3:rate*5]=0
    sf.write(out/'synthetic-actions-source.wav',audio,rate,subtype='FLOAT')
    syn=audio_info(out/'synthetic-actions-source.wav')
    def event(a,b,action,category='synthetic',**kw):return asdict(Event(syn['id'],category,a,b,action=action,enabled=True,requires_review=False,review_status='approved',**kw))
    examples={
      'filler':[event(1,1.2,'Remove','synthetic filler')],
      'cough':[event(2,2.2,'Remove','synthetic cough')],
      'pause':[event(3,5,'Shorten Pause',stage='pauses',target_duration=.5)],
      'breath':[event(5.2,5.7,'Reduce Volume','synthetic breath',gain_db=-12)],
      'nearby':[event(1,1.2,'Remove'),event(1.3,1.5,'Silence'),event(1.6,1.9,'Reduce Volume')]}
    samples={}
    for name,events in examples.items():
        ep=compile_plan(syn,events);samples[name]=render(ep,out/'listening-samples')
    # Generate 2 hours of repeated speech in bounded blocks; 1440 cut operations.
    stress=out/'stress-repeated-2h.wav'
    if not stress.exists():
        x,rate=sf.read(source['path'],dtype='float32',always_2d=True)
        with sf.SoundFile(stress,'w',samplerate=rate,channels=x.shape[1],subtype='FLOAT',format='RF64') as stream:
            for _ in range(1440):stream.write(x)
    longsource=audio_info(stress)
    events=[asdict(Event(longsource['id'],'repeated-fixture-cut',i*5+.1,i*5+.2,action='Remove',enabled=True,requires_review=False,review_status='approved')) for i in range(1440)]
    started=monotonic();longplan=compile_plan(longsource,events);compile_seconds=monotonic()-started
    measured=render(longplan,out/'stress-output')
    assert sf.info(measured['path']).frames==longplan['output_samples']
    assert fingerprint(original)==original_hash and fingerprint(source['path'])==source['id']
    evidence=dict(real_source=source,original_hash=original_hash,input_integrity_verified=True,unwanted_events=len(sounds),filler_events=len(f),pause_events=len(pauses),approved_pause_edits=len(chosen),real_output=manifest,listening_samples=samples,stress=dict(fixture='two hours of repeated five-second speech, not genuine long-form narration',source=longsource,decisions=len(events),compile_seconds=compile_seconds,render=measured,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),manual_listening_verified=False,human_annotated_pause_accuracy_verified=False)
    atomic_json(out/'verification.json',evidence);print(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
