"""Reproducible Stage 6 evidence, real fresh pipeline, and repeated-speech stress."""
from dataclasses import asdict
from pathlib import Path
import json
import resource
import subprocess
import sys
from time import monotonic
import numpy as np
import soundfile as sf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.pipeline import audio_info,fingerprint,atomic_json,Event,Pipeline
from auk_local.edit_plan import compile_plan
from auk_local.audio_editing import render as edit
from auk_local.leveling import render,Settings,PRESETS,capabilities
from auk_local.fillers import detect as fillers,default_dictionary,FillerSettings
from auk_local.pauses import detect,PauseSettings
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/stage6'
def load(p):return json.loads(Path(p).read_text())
def command(args,log):
    with (OUT/log).open('w') as stream:subprocess.run(list(map(str,args)),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
def summarize(m):
    keys=('integrated_lufs','true_peak_db','lra','rms_db','speech_variation_db','sample_count','sample_rate','channels','clipped_samples')
    return {side:{k:m[side+'_measurements'].get(k) for k in keys} for side in ('input','output')}
def main():
    OUT.mkdir(exist_ok=True);original=ROOT/'artifacts/reference/input-5s.wav';original_hash=fingerprint(original)
    denoised=OUT/'fresh-denoised.wav'
    if '--reuse-upstream' not in sys.argv:command([ROOT/'auk-local','edit','--input',original,'--instruction','Remove background noise','--output',denoised,'--device','hybrid','--quality','compact','--gpu-backend','vulkan'],'fresh-auk.log')
    if '--reuse-upstream' not in sys.argv:command([ROOT/'.venv-detection/bin/python','-m','auk_local.detection_worker','detect',denoised,OUT/'fresh-unwanted.json',ROOT/'artifacts/stage5/detection-settings.json'],'fresh-yamnet.log')
    atomic_json(OUT/'transcription-settings.json',dict(model='small',backend='ct2',timing='attention',language='en'))
    if '--reuse-upstream' not in sys.argv:command([ROOT/'.venv-transcription/bin/python','-m','auk_local.transcription_worker','transcribe',denoised,OUT/'fresh-transcript.json',OUT/'transcription-settings.json'],'fresh-crisper.log')
    if '--reuse-upstream' not in sys.argv:command([ROOT/'.venv-pauses/bin/python','-m','auk_local.pause_worker','analyze',denoised,OUT/'fresh-vad.json'],'fresh-silero.log')
    source=audio_info(denoised);transcript=load(OUT/'fresh-transcript.json');vad=load(OUT/'fresh-vad.json');sounds=load(OUT/'fresh-unwanted.json')['events'];f=fillers(transcript,source,default_dictionary(),FillerSettings());pauses=detect(vad,source,PauseSettings(),transcript,sounds+[asdict(e) for e in f])
    approved=[]
    for e in pauses:
        if e.estimated_savings>0:e.enabled=True;e.requires_review=False;e.review_status='approved';approved.append(asdict(e))
    # Approvals are deterministic harness choices; no claim of human review.
    plan=compile_plan(source,sounds+[asdict(e) for e in f]+approved,transcript,vad)
    edited=edit(plan,OUT/'fresh-edited',transcript);m=render(edited,OUT/'fresh-leveled',Settings(),vad)
    pipeline=Pipeline(OUT/'verified-pipeline.json');pipeline.denoised(source);pipeline.data.update(transcript=transcript,vad=vad,editing_plan=plan,leveling_settings=asdict(Settings()));pipeline.data['stages'].update(editing=dict(status='complete',output=edited),leveling=dict(status='complete',source_id=edited['id'],output=m));pipeline.save();assert pipeline.export_input==m
    integrity={str(p):fingerprint(p) for p in (original,denoised,Path(edited['path']))}
    # Representative real speech at controlled phrase gains plus synthetic breath.
    x,rate=sf.read(ROOT/'artifacts/reference/input-15s.wav',dtype='float32',always_2d=True);x=x.mean(axis=1);x=x/max(.01,np.max(np.abs(x)))*.65
    silence=np.zeros(rate);breath=.008*np.random.default_rng(42).normal(size=rate)
    blocks=[x*.07,silence,x*.35,breath,silence,x];samples=np.concatenate(blocks);sf.write(OUT/'controlled-real-speech.wav',samples,rate,subtype='FLOAT');controlled=audio_info(OUT/'controlled-real-speech.wav');duration=len(samples)/rate
    events=[asdict(Event(controlled['id'],'Breathing',31,32,action='Reduce Volume',gain_db=-18,enabled=True,requires_review=False,review_status='approved'))]
    events += [asdict(Event(controlled['id'],'Junction fixture',a,a+.15,action='Remove',enabled=True,requires_review=False,review_status='approved')) for a in (1,17,36)]
    cm=edit(compile_plan(controlled,events),OUT/'controlled-edited')
    command([ROOT/'.venv-pauses/bin/python','-m','auk_local.pause_worker','analyze',OUT/'controlled-real-speech.wav',OUT/'controlled-vad.json'],'controlled-silero.log')
    cvad=load(OUT/'controlled-vad.json')
    comparison={}
    for name,settings in PRESETS.items():
        result=render(cm,OUT/'preset-comparison',Settings(**settings),cvad);comparison[name]=dict(manifest=result['path'].replace('leveled.wav','manifest.json'),measurements=summarize(result),warnings=result['warnings'])
        if name=='Balanced Narration':
            balanced=result
            assert result['output_measurements']['speech_variation_db'] < result['input_measurements']['speech_variation_db']-3, 'Controlled real-speech phrase variation did not improve'
    listening=OUT/'listening-samples';listening.mkdir(exist_ok=True)
    for name,a,b in [('quiet',2,8),('loud',38,45),('transition',12,21),('reduced-breath',29,34),('silence',14,17),('junction',.5,2.5)]:
        for label,path in [('before',cm['path']),('after',balanced['path'])]:
            with sf.SoundFile(path) as f:f.seek(round(a*rate));part=f.read(round((b-a)*rate));sf.write(listening/(name+'-'+label+'.wav'),part,rate,subtype='FLOAT')
    # Existing Stage 5 two-hour edited fixture, real speech repeated; no new AI inference.
    prior=load(ROOT/'artifacts/stage5/verification.json')['stress']['render']
    from auk_local.pauses import union
    base=union([[a,b] for a,b,score,*_ in load(ROOT/'artifacts/stage5/vad.json')['frames'] if score>=.5])
    longvad=dict(source_id=load(ROOT/'artifacts/stage5/verification.json')['stress']['source']['id'],frames=[[a+i*5,b+i*5,1] for i in range(1440) for a,b in base])
    started=monotonic();stress=render(prior,OUT/'stress-output',Settings(),longvad)
    assert stress['sample_count']==prior['sample_count']
    assert fingerprint(original)==original_hash
    assert all(fingerprint(p)==h for p,h in integrity.items())
    evidence=dict(capabilities=capabilities(),fresh_pipeline=dict(edited=edited,leveled=m,summary=summarize(m),pause_edits=len(approved)),preset_comparison=comparison,controlled_source=cm,stress=dict(fixture='two-hour repeated real speech with 1440 Stage 5 cut junctions; not genuine long narration',manifest=stress['path'].replace('leveled.wav','manifest.json'),seconds=monotonic()-started,speech_evidence='repeated cached Silero regions from the repeated five-second source',render_seconds=stress['render_seconds'],sample_count=stress['sample_count'],peak_python_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,peak_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,summary=summarize(stress)),integrity=integrity,input_integrity_verified=True,manual_listening_verified=False,genuine_long_narration_verified=False,listening_samples=str(listening))
    atomic_json(OUT/'verification.json',evidence);print(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
