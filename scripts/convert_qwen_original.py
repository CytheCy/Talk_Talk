"""Convert verified local active Qwen tensors without quantizing their storage types."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];source=ROOT/'models/Qwen2.5-Omni-3B';work=ROOT/'cache/qwen-original-index';work.mkdir(parents=True,exist_ok=True)
index=json.loads((source/'model.safetensors.index.json').read_text());weights={k:v for k,v in index['weight_map'].items() if k.startswith(('thinker.model.','thinker.audio_tower.'))}
if len(weights)!=923:raise RuntimeError(f'Unexpected active tensor count {len(weights)}')
(work/'model.safetensors.index.json').write_text(json.dumps({'weight_map':weights},sort_keys=True)+'\n')
for shard in set(weights.values()):
 path=work/shard
 if not path.exists():path.symlink_to(source/shard)
output=ROOT/'models/AuK-GGUF/qwen2.5-omni-3b-original.gguf';partial=output.with_suffix('.converting.gguf');tool=ROOT/'build/audio-vulkan/bin/audiocpp_gguf'
subprocess.run([str(tool),'--input',str(work/'model.safetensors.index.json'),'--root',str(ROOT/'models/AuK-GGUF'),'--output',str(partial),'--type','orig','--family','auk','--model-spec',str(ROOT/'upstream/audio.cpp/model_specs/auk.json'),'--no-sidecars','--allow-missing-model-spec','--overwrite'],check=True)
inspection=subprocess.check_output([str(tool),'--inspect',str(partial)],text=True)
if 'tensors=923' not in inspection.splitlines():raise RuntimeError('Converted tensor count mismatch')
partial.replace(output);report=dict(source=json.loads((source/'source.json').read_text()),filename=output.name,tensor_count=923,storage_type='orig',quantized=False,sha256=hashlib.file_digest(output.open('rb'),'sha256').hexdigest(),passed=True,inspection=inspection)
(ROOT/'artifacts/qwen-original-conversion.json').write_text(json.dumps(report,indent=2)+'\n');print('Original Qwen component converted and inspected',flush=True)
