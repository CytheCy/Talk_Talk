"""Rebuild aggregate evidence from per-recording reports, including partial suites."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'artifacts/recording-summary.json');a=p.parse_args();rows=[]
for metadata in sorted((ROOT/'artifacts').glob('recordings-*/output-*.wav.json')):
 try:
  report=json.loads(metadata.read_text());duration=report['samples']/report['sample_rate'];label=metadata.name.removeprefix('output-').removesuffix('.wav.json');folder=metadata.parent
  quality_path=folder/f'quality-{label}.json';quality=json.loads(quality_path.read_text()) if quality_path.exists() else {}
  telemetry=json.loads((folder/f'resources-{label}.json').read_text());samples=telemetry['samples']
  outputs=[row for row in quality.get('results',[]) if Path(row['file']).name==metadata.name.removesuffix('.json')]
  row=dict(folder=str(folder.relative_to(ROOT)),seconds=duration,profile=report['profile'],backend=report['gpu_backend'],quality=report['quality'],application_seconds=report['total_seconds'],process_seconds=telemetry['total_seconds'],real_time_factor=report['total_seconds']/duration,actual_devices=report['chunks'][0]['devices'],peak_memory_pressure_bytes=max(s['system_used_bytes'] for s in samples),swap_growth_bytes=max(s['swap_used_bytes'] for s in samples)-samples[0]['swap_used_bytes'],asr_plan=quality.get('asr_plan',{'scope':'full_recording','coverage_fraction':1}),evaluation_complete=bool(outputs),quality_result=outputs[-1] if outputs else None)
  rows.append(row)
 except (OSError,ValueError,KeyError):continue
result=dict(kind='actual_trained_AuK_recordings',subjective_listening_accepted=False,results=rows);a.output.parent.mkdir(parents=True,exist_ok=True);temporary=a.output.with_suffix('.json.part');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(a.output);print('Recorded',len(rows),'real edits;',sum(r['evaluation_complete'] for r in rows),'complete evaluations')
