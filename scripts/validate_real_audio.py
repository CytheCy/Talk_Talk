"""Fresh full-pipeline validation or comparison of immutable cached Stage 5 artifacts."""
import argparse
from dataclasses import asdict,replace
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.pipeline import Pipeline,audio_info,atomic_json,fingerprint
from auk_local.leveling import Settings,PRESETS,METHODS,render,measure,run
from auk_local.validation import annotation_metrics
ROOT=Path(__file__).resolve().parents[1]


def profiled(source,vad,settings,directory):
    import psutil
    request=directory/(str(uuid.uuid4())+'.request.json');response=request.with_suffix('.result.json')
    atomic_json(request,dict(command='render',source=source,directory=str(directory),settings=asdict(settings),vad=vad,result=str(response)))
    start=time.monotonic();peak=0
    with request.with_suffix('.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-m','auk_local.leveling_worker',str(request)],stdout=log,stderr=log,cwd=ROOT)
        monitor=psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                processes=[monitor]+monitor.children(recursive=True)
                rss=0
                for child in processes:
                    try:rss+=child.memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss)
            except psutil.NoSuchProcess:pass
            time.sleep(.02)
        if proc.returncode:raise RuntimeError(request.with_suffix('.log').read_text()[-4000:])
    manifest=json.loads(response.read_text())['manifest'];request.unlink();response.unlink()
    return dict(manifest=manifest,wall_seconds=time.monotonic()-start,peak_process_tree_rss_mib=peak/1024**2,memory_method='20 ms sampled sum of worker and descendant RSS; shared pages may be counted more than once')


def listening(directory,paths,results,source,case):
    import soundfile as sf
    directory.mkdir(exist_ok=True)
    measured={name:measure(path)['integrated_lufs'] for name,path in paths.items()}
    target=min([v for v in measured.values() if v is not None],default=-30)
    source_stats=next(iter(results.values()))['manifest']['input_measurements']
    centers=[('phrase-boundary',p[0]) for p in source_stats['speech_phrases'][:4]]
    windows=[w for w in source_stats['speech_windows'] if w[3] and w[2] is not None]
    if windows:
        centers.extend([('quiet-speech',min(windows,key=lambda w:w[2])[0]),('loud-speech',max(windows,key=lambda w:w[2])[0])])
        if len(windows)>1:centers.append(('volume-change',max(zip(windows,windows[1:]),key=lambda w:abs(w[0][2]-w[1][2]))[1][0]))
    manifest=next(iter(results.values()))['manifest']
    centers.extend(('protected-reduction',a) for a,b in manifest['protected_regions'][:3])
    plan=json.loads(Path(source['timeline_path']).with_name('plan.json').read_text())
    centers.extend(('edit',j['output_start']/source['sample_rate']) for j in json.loads(Path(source['timeline_path']).read_text()).get('junctions',[])[:3])
    # Human-provided challenging centers use edited timeline coordinates.
    centers.extend((c['label'],c['seconds']) for c in case.get('listening_centers',[]))
    mapping=json.loads(Path(source['timeline_path']).read_text())
    def original_time(t):
        pos=round(t*source['sample_rate'])
        for segment in mapping['segments']:
            if segment['output_start']<=pos<segment['output_end']:return (segment['source_start']+pos-segment['output_start'])/source['sample_rate']
        return t
    rows=[]
    for name,path in paths.items():
        safe=''.join(c if c.isalnum() else '-' for c in name)
        actual=directory/(safe+'-actual.wav');matched=directory/(safe+'-matched.wav')
        # Decode MP3 and other inputs to a browser-playable WAV, preserving time.
        run(['-v','error','-i',path,'-c:a','pcm_s24le',actual])
        gain=min(0,target-measured[name]) if measured[name] is not None else 0
        run(['-v','error','-i',path,'-af',f'volume={gain}dB','-c:a','pcm_s24le',matched])
        links=[]
        for i,(label,t) in enumerate(centers):
            center=original_time(t) if name in ('Original','AuK-denoised') else t
            for kind,full in [('actual',actual),('matched',matched)]:
                clip=directory/f'{safe}-{i}-{kind}.wav'
                run(['-v','error','-ss',max(0,center-1.5),'-i',full,'-t',3,'-c:a','pcm_s24le',clip])
                links.append(f'<li>{html.escape(label)} ({kind}) <audio controls preload="none" src="{clip.name}"></audio></li>')
        rows.append(f'<h2>{html.escape(name)}</h2><p>Actual <audio controls preload="none" src="{actual.name}"></audio> Matched <audio controls preload="none" src="{matched.name}"></audio></p><ul>'+''.join(links)+'</ul>')
    (directory/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Listening comparison</title><h1>Listening comparison — human review pending</h1><p>Matched files use attenuation only to a common integrated LUFS. Original and denoised clip centers are mapped back through Stage 5; edits can change surrounding context. Quiet-consonant and breath clips require manual labels when not available.</p>'+''.join(rows))
    return dict(page=str(directory/'index.html'),matched_target_lufs=target,human_evaluated=False,clip_centers_edited_timeline=centers)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cases',default='tests/fixtures/real_audio/cases.json');parser.add_argument('--output',default='artifacts/quality-refinement');parser.add_argument('--full',action='store_true');args=parser.parse_args()
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True);report=dict(cases={},human_listening=False,genuine_long_form_validated=False)
    cases=json.loads(Path(args.cases).read_text())
    for case in cases:
        directory=out/case['name'];directory.mkdir(exist_ok=True);project=None
        if args.full:
            from auk_local.automation import Orchestrator
            project=Pipeline(directory/('full-'+str(uuid.uuid4()))/'project.json');project.original(audio_info(case['original']))
            config=json.loads(Path(case.get('config','artifacts/stage7/automatic.json')).read_text())
            project.data['leveling_settings']=asdict(replace(Settings(),fallback='retain-edited'));project.save()
            config.update(output_dir=str(directory/'full-exports'),filename='validation-'+uuid.uuid4().hex[:8],collision='rename')
            started=time.monotonic();status=Orchestrator(project).run(config);full_seconds=time.monotonic()-started
            if status['status']!='Completed':raise RuntimeError(status)
            source=project.leveling_input;vad=project.data.get('vad');denoised=project.active['path']
        else:
            source=json.loads(Path(case['stage5_manifest']).read_text());vad=json.loads(Path(case['vad']).read_text()) if case.get('vad') else None;denoised=case.get('denoised');full_seconds=None
        upstream=[case.get('original'),denoised,source['path'],source['timeline_path'],source['transcript_path']]
        hashes={str(p):fingerprint(p) for p in upstream if p}
        results={}
        variants={name:replace(Settings(),method=name) for name in METHODS}
        variants.update({name:Settings(**values) for name,values in PRESETS.items() if name.startswith('Phrase-Aware ')})
        for name,settings in variants.items():
            print(case['name'],name,flush=True);results[name]=profiled(source,vad,settings,directory)
        selected=profiled(source,vad,replace(Settings(),method='Automatic Selection',authorized_methods=['Existing Dynamic Normalization','Phrase-Aware Leveling','Loudness Only'],fallback='retain-edited'),directory)
        paths={'Stage 5 edited':source['path'],**{k:v['manifest']['path'] for k,v in results.items()},'Final selected':selected['manifest']['path']}
        if case.get('original'):paths={'Original':case['original'],**paths}
        if denoised:paths={'AuK-denoised':denoised,**paths}
        reference_metrics=dict(status='Not measured: no source-bound manual annotations supplied')
        if case.get('annotations'):
            ref=json.loads(Path(case['annotations']).read_text());plan=json.loads(Path(source['timeline_path']).with_name('plan.json').read_text())
            predictions=sum([project.data.get(k,[]) for k in ('events','filler_events','pause_events')],[]) if project else json.loads(Path(case['predictions']).read_text())
            reference_metrics=annotation_metrics(ref,predictions,plan,fingerprint(case['original']))
        listen=listening(directory/'listening',paths,results,source,case)
        assert all(fingerprint(p)==value for p,value in hashes.items()),'Upstream files changed'
        report['cases'][case['name']]=dict(description=case.get('description'),results=results,selected=selected,listening=listen,reference_metrics=reference_metrics,upstream_integrity=hashes,full_pipeline_seconds=full_seconds,project=str(project.path) if project else None)
        atomic_json(out/'comparison.json',report)
    rows=['# Measured leveling comparison','', 'Human listening is pending. Lower variation is not proof of better subjective quality.','', '| Recording / method | Phrase P90−P10 dB (window fallback if <2 phrases) | Active-window P90−P10 dB | LUFS | LRA | dBTP | Clipped | Seconds | Peak tree MiB |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v):return '—' if v is None else f'{v:.2f}' if isinstance(v,float) else str(v)
    notes=[]
    for name,case in report['cases'].items():
        for method,result in case['results'].items():
            m=result['manifest']['output_measurements'];values=[name+' / '+method,m['speech_variation_db'],m['speech_window_variation_db'],m['integrated_lufs'],m['lra'],m['true_peak_db'],m['clipped_samples'],result['wall_seconds'],result['peak_process_tree_rss_mib']];rows.append('| '+' | '.join(map(fmt,values))+' |')
        notes.extend(['',f"{name}: selected **{case['selected']['manifest']['selected_algorithm']}**. Listening: {case['listening']['page']}. Full pipeline seconds: {case['full_pipeline_seconds']}.",''])
    rows.extend(notes)
    (out/'comparison.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':main()
