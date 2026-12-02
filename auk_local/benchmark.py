"""Supervised trained-audio benchmarks; separate from synthetic operator probes."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
from .configuration import CPU_PROFILES,resolve_selection


def summarize(edit,telemetry):
    chunks=edit['chunks'];samples=telemetry['samples'];warm=[c['inference_seconds'] for c in chunks[1:]]
    return dict(
        process_seconds=telemetry['total_seconds'],application_seconds=edit['total_seconds'],
        real_time_factor=telemetry['total_seconds']/(edit['samples']/edit['sample_rate']),
        first_chunk_seconds=chunks[0]['inference_seconds'],warm_chunk_median_seconds=statistics.median(warm) if warm else None,
        chunk_timing_scope='native batch wall time after external encoder prepass' if edit['gpu_backend']=='vulkan' else 'engine inference excluding initial model load',
        peak_memory_pressure_bytes=max(s['system_used_bytes'] for s in samples),
        peak_system_nonfree_bytes=max((s.get('system_nonfree_bytes',0) for s in samples),default=0) or None,
        peak_process_rss_bytes=max(s['rss_bytes'] for s in samples),
        swap_growth_bytes=max(s['swap_used_bytes'] for s in samples)-samples[0]['swap_used_bytes'],
        actual_devices=chunks[0]['devices'],component_timings=[c.get('component_seconds',c.get('component_times',{})) for c in chunks],
        numerical_or_audio_quality_not_evaluated=True,
    )


def benchmark_audio(root,input_path,instruction,profiles,output_dir,backend=None,quality=None,seed=42,config_path=None):
    folder=Path(output_dir).resolve();folder.mkdir(parents=True,exist_ok=True)
    config_path=Path(config_path or root/'config/default.json').resolve()
    config=json.loads(config_path.read_text());rows=[]
    for profile in dict.fromkeys(profiles):
        selection=resolve_selection(config,device=profile,gpu_backend=None if profile in CPU_PROFILES else backend,quality=None if profile in CPU_PROFILES else quality,seed=seed)
        output=folder/(profile+'.wav');resources=folder/(profile+'-resources.json')
        command=[sys.executable,str(root/'scripts/run_measured.py'),'--report',str(resources),'--min-available-gib','4','--',str(root/'auk-local'),'--config',str(config_path),'edit','--input',str(Path(input_path).resolve()),'--instruction',instruction,'--output',str(output),'--device',profile,'--gpu-backend',selection['gpu_backend'],'--quality',selection['quality'],'--seed',str(seed)]
        with (folder/(profile+'.stdout')).open('w') as out,(folder/(profile+'.stderr')).open('w') as err:subprocess.run(command,stdout=out,stderr=err,check=True)
        report=summarize(json.loads(Path(str(output)+'.json').read_text()),json.loads(resources.read_text()))
        rows.append(dict(profile=profile,selection=selection,**report))
        (folder/'results.json').write_text(json.dumps(dict(kind='trained_AuK_audio',results=rows),indent=2)+'\n')
        print(json.dumps(dict(event='benchmark_profile_complete',profile=profile,process_seconds=report['process_seconds'])),file=sys.stderr,flush=True)
    return dict(kind='trained_AuK_audio',report=str(folder/'results.json'),results=rows)
