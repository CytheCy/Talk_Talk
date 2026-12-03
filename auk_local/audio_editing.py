"""Bounded-memory, lossless Stage 5 rendering; FFmpeg decode, float WAV output.

No speech synthesis, normalization, compression or lossy intermediate. Source
samples outside explicit gain envelopes and junction windows are copied exactly.
"""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from .pipeline import fingerprint, audio_info, atomic_json
from .edit_plan import ENGINE_VERSION, Timeline, derive_transcript, digest
from .cancellation import check_cancel

BLOCK=65536

def render(plan, directory, transcript=None, cancel=None, progress=None, preview=False):
    import numpy as np
    import soundfile as sf
    if digest({k:v for k,v in plan.items() if k!='hash'})!=plan.get('hash'):raise ValueError('Corrupt edit plan hash')
    if not plan['valid'] or plan['conflicts']:raise ValueError('Resolve destructive conflicts before rendering')
    check_cancel(cancel)
    source=plan['source'];path=Path(source['path']);directory=Path(directory)
    if fingerprint(path)!=source['id']:raise ValueError('Stale source audio')
    directory.mkdir(parents=True,exist_ok=True)
    rate=source['sample_rate'];channels=source['channels'];settings=plan['settings']
    ffversion=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0]
    key=digest([source['id'],plan['hash'],settings,ffversion,ENGINE_VERSION,sf.__version__,np.__version__])
    if preview:
        for old in directory.glob('preview-*/manifest.json'):
            manifest=json.loads(old.read_text())
            if manifest.get('cache_key')==key and Path(manifest['path']).exists() and fingerprint(manifest['path'])==manifest['output_hash']:
                return manifest
    # Float64 intermediates also retain PCM32/float64 source precision.
    precision=sf.info(path).subtype
    wide=precision in ('PCM_32','DOUBLE');dtype='float64' if wide else 'float32'
    width=8 if wide else 4;subtype='DOUBLE' if wide else 'FLOAT'
    estimate=(plan['source_samples']+plan['output_samples'])*channels*width+1024*1024
    if shutil.disk_usage(directory).free<estimate:raise OSError('Insufficient disk space for lossless render')
    ident=('preview-' if preview else 'edited-')+str(uuid.uuid4())
    final=directory/ident;started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='.render-',dir=directory) as temp:
        temp=Path(temp);decoded=temp/'decoded.wav';wav=temp/'edited.wav'
        # Keep verified lossless decode and processed blocks for changed previews.
        # New WAVs still require sequential assembly; unchanged DSP is reused.
        cache=directory/'.preview-cache';cached=None
        decode_key=digest([source['id'],ffversion,ENGINE_VERSION,subtype,sf.__version__,np.__version__])
        if preview:
            cache.mkdir(exist_ok=True);cached=cache/(decode_key+'.wav');meta=cached.with_suffix('.json')
            if cached.exists() and meta.exists():
                try:
                    metadata=json.loads(meta.read_text())
                    if fingerprint(cached)==metadata.get('sha256'):decoded=cached
                except (OSError,ValueError):pass
        if decoded!=cached:
            with (temp/'decode-error.log').open('w+') as errors:
                p=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:a:0','-c:a','pcm_f64le' if wide else 'pcm_f32le','-rf64','auto',str(decoded)],stdout=subprocess.DEVNULL,stderr=errors)
                try:
                    while p.poll() is None:
                        check_cancel(cancel);time.sleep(.02)
                    if p.returncode:
                        errors.seek(0);raise RuntimeError(errors.read()[-2000:])
                finally:
                    if p.poll() is None:p.terminate();p.wait()
            if preview:
                check_cancel(cancel)
                if fingerprint(path)!=source['id']:raise ValueError('Source changed during decoding')
                checksum=fingerprint(decoded)
                try:os.link(decoded,cached)
                except FileExistsError:
                    # Existing invalid cache is never trusted or overwritten.
                    if fingerprint(cached)!=checksum:cached=None
                if cached:
                    atomic_json(cached.with_suffix('.json'),dict(version=1,sha256=checksum))
                    decoded=cached
        with sf.SoundFile(decoded) as inp, sf.SoundFile(wav,'w',samplerate=rate,channels=channels,subtype=subtype,format='WAV' if plan['output_samples']*channels*width<4_000_000_000 else 'RF64') as out:
            if len(inp)!=plan['source_samples'] or inp.samplerate!=rate or inp.channels!=channels:raise ValueError('Decoded source metadata mismatch')
            gains=[op for op in plan['operations'] if op['action'] in ('Silence','Reduce Volume')]
            def read(a,b):
                relevant=[op for op in gains if op['start']<b and a<op['end']]
                fades=[f for f in plan.get('boundary_fades',[]) if f['start']<b and a<f['end']]
                processed=None
                if preview and (relevant or fades):
                    processed=cache/(digest([decode_key,a,b,relevant,fades,settings])+'.npy')
                    if processed.exists():
                        try:
                            data=np.load(processed,allow_pickle=False)
                            if data.shape==(b-a,channels) and data.dtype==dtype:return data
                        except (OSError,ValueError):pass
                inp.seek(a);data=inp.read(b-a,dtype=dtype,always_2d=True)
                envelope=np.ones(b-a,dtype='float32')
                for op in relevant:
                    x,y=max(a,op['start']),min(b,op['end'])
                    if x>=y:continue
                    gain=0 if op['action']=='Silence' else 10**(op['gain_db']/20)
                    positions=np.arange(x,y)
                    ni=round(settings['fade_out_ms']/1000*rate) if op['action']=='Silence' else round(settings['gain_transition_ms']/1000*rate)
                    no=round(settings['fade_in_ms']/1000*rate) if op['action']=='Silence' else ni
                    ni=min(ni,(op['end']-op['start'])//2);no=min(no,(op['end']-op['start'])//2)
                    weight=np.ones(y-x,dtype='float32')
                    if ni:weight=np.minimum(weight,(positions-op['start'])/ni)
                    if no:weight=np.minimum(weight,(op['end']-1-positions)/no)
                    envelope[x-a:y-a]=np.minimum(envelope[x-a:y-a],1-(1-gain)*weight)
                for fade in plan.get('boundary_fades',[]):
                    x,y=max(a,fade['start']),min(b,fade['end'])
                    if x>=y:continue
                    pos=np.arange(x,y);den=max(1,fade['end']-fade['start']-1)
                    weight=(pos-fade['start'])/den if fade['direction']=='in' else (fade['end']-1-pos)/den
                    envelope[x-a:y-a]=np.minimum(envelope[x-a:y-a],weight)
                data*=envelope[:,None]
                if processed is not None:
                    staging=temp/'block.npy';np.save(staging,data,allow_pickle=False)
                    os.replace(staging,processed)
                return data
            segments=plan['segments'];written=0
            for i,s in enumerate(segments):
                check_cancel(cancel)
                a,b=s['source_start'],s['source_end'];fade=s['crossfade']
                if fade:
                    left=read(segments[i-1]['source_end']-fade,segments[i-1]['source_end']);right=read(a,a+fade)
                    ramp=np.linspace(0,1,fade,dtype='float32')[:,None]
                    if settings['curve']=='equal-power':mixed=left*np.cos(ramp*np.pi/2)+right*np.sin(ramp*np.pi/2)
                    else:mixed=left*(1-ramp)+right*ramp
                    out.write(mixed);written+=fade
                end=b-(segments[i+1]['crossfade'] if i+1<len(segments) else 0)
                for start in range(a+fade,end,BLOCK):
                    check_cancel(cancel);chunk=read(start,min(end,start+BLOCK));out.write(chunk);written+=len(chunk)
                    if progress:progress(dict(progress=written/max(1,plan['output_samples']),elapsed=time.monotonic()-started))
            if written!=plan['output_samples']:raise ValueError('Rendered sample count differs from plan')
        check_cancel(cancel)
        info=audio_info(wav)
        if abs(info['duration']-plan['output_samples']/rate)>1/rate:raise ValueError('FFprobe duration mismatch')
        if sf.info(wav).frames!=plan['output_samples']:raise ValueError('Output sample mismatch')
        if fingerprint(path)!=source['id']:raise ValueError('Source changed during rendering')
        timeline=Timeline(plan);derived=derive_transcript(plan,transcript)
        mapping=timeline.export()
        mapping['events']=[dict(id=r['event']['id'],stage=r['event']['stage'],source_start=r['start'],source_end=r['end'],output_intervals=timeline.map_interval(r['start'],r['end'])) for r in plan['rows']]
        atomic_json(temp/'timeline.json',mapping);atomic_json(temp/'transcript.json',derived);atomic_json(temp/'plan.json',plan)
        manifest=dict(version=1,id=ident,source_id=source['id'],source_hash=source['id'],output_hash=info['id'],plan_hash=plan['hash'],settings=settings,created_at=datetime.now(timezone.utc).isoformat(),duration=plan['output_samples']/rate,sample_rate=rate,channels=channels,sample_count=plan['output_samples'],pcm_format='IEEE_FLOAT_64' if wide else 'IEEE_FLOAT_32',ffmpeg_version=ffversion,engine_version=ENGINE_VERSION,path=str(final/'edited.wav'),timeline_path=str(final/'timeline.json'),transcript_path=str(final/'transcript.json'),dependencies=dict(numpy=np.__version__,soundfile=sf.__version__),cache_key=key,temporary_preview=preview,render_seconds=time.monotonic()-started)
        atomic_json(temp/'manifest.json',manifest)
        if decoded.parent==temp:decoded.unlink()
        (temp/'decoded.wav').unlink(missing_ok=True)
        (temp/'decode-error.log').unlink(missing_ok=True)
        check_cancel(cancel)
        os.rename(temp,final) # Publish the complete artifact directory in one operation.
    return manifest


def waveform(path,bins=3000):
    import soundfile as sf
    peaks=[]
    with sf.SoundFile(path) as f:
        step=max(1,(len(f)+bins-1)//bins)
        for a in range(0,len(f),step):
            f.seek(a);x=f.read(min(step,len(f)-a),dtype='float32',always_2d=True)
            peaks.append([float(x.min()),float(x.max())])
    return peaks
