"""File editing API shared by the CLI and future local applications."""
import contextlib
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
import torch
from .audio import open_source_audio, windows, stitch
from .cancellation import check_cancel
from .engine import Engine, ROOT
from .recovery import load_chunk
from .models import stat_signature
from .configuration import resolve_selection

@dataclass(frozen=True)
class EditOptions:
    device: str | None = None
    gpu_backend: str | None = None
    quality: str | None = None
    components: dict | None = None
    seed: int | None = None
    resume: bool = False
    postprocess: str = 'none'
    suppression_strength: float = .8


def edit_file(input_path, instruction, output_path, options=None, *, progress=None, cancel=None):
    """Edit locally, emitting progress dictionaries and retaining recoverable chunks.

    A threading.Event may request cancellation. Native GPU polling checks it every
    200 ms; PyTorch checks it between major components. Requested devices never
    silently fall back. Run the calling process under with-hardware.sh for local
    Intel runtime paths, as for the CLI.
    """
    check_cancel(cancel)
    options=options or EditOptions()
    config=json.loads((ROOT/'config/default.json').read_text())
    options=replace(options,**resolve_selection(config,device=options.device,gpu_backend=options.gpu_backend,quality=options.quality,seed=options.seed))
    if not instruction or not instruction.strip():raise ValueError('An editing instruction is required')
    if options.postprocess not in ['none','original-phase'] or not 0<=options.suppression_strength<=1:raise ValueError('Invalid postprocessing settings')
    check_cancel(cancel)
    assignments=dict(config.get('components',{}) if options.components is None else options.components)
    def emit(event):
        if progress is not None:progress(event)
    source=Path(input_path);destination=Path(output_path)
    if source.resolve()==destination.resolve():raise ValueError('Output must differ from input')
    with open_source_audio(source, cancel) as audio:
        sr = audio.samplerate
        x = audio.read(dtype='float32', always_2d=True).mean(axis=1)
    if not len(x) or not np.isfinite(x).all():raise ValueError('Input must contain finite audio samples')
    source_sr=sr;original_length=len(x)
    if sr!=24000:
        import torchaudio
        x=torchaudio.functional.resample(torch.from_numpy(x),sr,24000).numpy();sr=24000
    implementation=[ROOT/'auk_local'/name for name in ['editor.py','engine.py','blocks.py','npu_ffn.py','vulkan.py','audio.py']]
    implementation += [ROOT/'config/auk-external-latents.json',ROOT/'patches/audio-cpp-external-latents.patch']
    sources=[ROOT/'models'/name/'source.json' for name in ['AuK-Flash','Qwen2.5-Omni-3B','AuK-GGUF']]
    fingerprint=hashlib.sha256(b''.join(path.read_bytes() for path in implementation+sources if path.exists())+stat_signature(options.gpu_backend,options.quality,options.device)).hexdigest()
    settings=dict(instruction=instruction,device=options.device,gpu_backend=options.gpu_backend,quality=options.quality,assignments=assignments,seed=options.seed,engine_fingerprint=fingerprint,format=3)
    with source.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256')
    digest.update(json.dumps(settings,sort_keys=True).encode());key=digest.hexdigest()
    cache=destination.with_name(destination.name+'.work')/key;cache.mkdir(parents=True,exist_ok=True)
    engine=None;backend=None;chunks=[];reports=[];start_time=time.perf_counter()
    try:
        spans=list(windows(len(x),120000,12000))
        reusable=set()
        if options.resume:
            for index,(start,end) in enumerate(spans):
                check_cancel(cancel)
                if load_chunk(cache/f'{index:06}.wav',cache/f'{index:06}.json',sr,end-start,options.seed+index) is not None:reusable.add(index)
            emit(dict(event='recovery_checked',reused_chunks=len(reusable),total=len(spans)))
        use_vulkan=options.gpu_backend=='vulkan' and options.device not in ['cpu','cpu-reference','lowest-memory']
        if use_vulkan and len(reusable)<len(spans):
            from .vulkan import VulkanBatchEngine
            backend=VulkanBatchEngine(options.device,assignments,options.quality)
            backend.run(x,sr,instruction,options.seed,spans,cache,options.resume,progress=emit,cancel=cancel)
        for index,(start,end) in enumerate(spans):
            check_cancel(cancel)
            path=cache/f'{index:06}.wav';metadata=cache/f'{index:06}.json'
            recovered=load_chunk(path,metadata,sr,end-start,options.seed+index) if options.resume or use_vulkan else None
            if recovered is not None:
                y,report=recovered
            else:
                if use_vulkan:raise RuntimeError('Vulkan did not produce a valid completed chunk')
                if engine is None:
                    with contextlib.redirect_stdout(sys.stderr):engine=Engine(options.device,assignments=assignments,quality=options.quality,cancel=cancel)
                block=np.pad(x[start:end],(0,120000-(end-start)))
                with contextlib.redirect_stdout(sys.stderr):
                    y,out_sr,report=engine.edit(torch.from_numpy(block[None]),sr,instruction,options.seed+index)
                if out_sr!=sr:raise RuntimeError('Unexpected model sample rate')
                y=y.squeeze().detach().numpy()[:end-start]
                if len(y)!=end-start or not np.isfinite(y).all():raise RuntimeError('Invalid generated chunk')
                temporary=path.with_suffix('.tmp.wav');sf.write(temporary,y,sr,subtype='FLOAT');temporary.replace(path)
                report['audio_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                partial=metadata.with_suffix('.json.part');partial.write_text(json.dumps(report,indent=2)+'\n');partial.replace(metadata)
            chunks.append((start,y));reports.append(report)
            if not use_vulkan:
                emit(dict(event='progress',completed=index+1,total=len(spans),elapsed_seconds=time.perf_counter()-start_time,estimated_remaining_seconds=(time.perf_counter()-start_time)/(index+1)*(len(spans)-index-1),devices=report['devices']))
        output=stitch(chunks,len(x),12000)
        if options.postprocess=='original-phase':
            from .postprocess import original_phase
            output=original_phase(x,output,sr,options.suppression_strength)
        if source_sr!=sr:
            import torchaudio
            output=torchaudio.functional.resample(torch.from_numpy(output),sr,source_sr).numpy()
        output=np.pad(output,(0,max(0,original_length-len(output))))[:original_length]
        check_cancel(cancel)
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_name(destination.stem+'.tmp'+destination.suffix)
        sf.write(temporary,output,source_sr);temporary.replace(destination)
        report=dict(output=str(destination),sample_rate=source_sr,samples=len(output),profile=options.device,gpu_backend=options.gpu_backend,quality=options.quality,seed=options.seed,chunks=reports,total_seconds=time.perf_counter()-start_time,quality_validated=False,reused_chunks=len(reusable),performed_inference_chunks=len(spans)-len(reusable),postprocess=dict(method=options.postprocess,strength=options.suppression_strength if options.postprocess!='none' else None,complementary=options.postprocess!='none'))
        metadata=Path(str(destination)+'.json');partial=metadata.with_suffix('.json.part');partial.write_text(json.dumps(report,indent=2)+'\n');partial.replace(metadata)
        return report
    finally:
        if backend is not None:backend.close()
        if engine is not None:engine.close()
