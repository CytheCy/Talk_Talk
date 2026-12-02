"""NPU/OpenVINO encoder plus a persistent Vulkan GGUF session per recording."""
import hashlib,json,os,re,signal,subprocess,sys,time
from pathlib import Path
import numpy as np,soundfile as sf,torch
from safetensors import safe_open
from .engine import Encoder,ROOT
from .recovery import load_chunk
from .reporting import native_component_seconds
from .cancellation import check_cancel

class VulkanBatchEngine:
    def __init__(self,profile,assignments=None,quality='compact'):
        if quality not in ['compact','balanced']:raise ValueError('Vulkan requires compact (Q8) or balanced (F16 generator) quality')
        from .native_build import verify
        verify(ROOT/'build/audio-vulkan/auk-local-build.json',ROOT/'build/audio-vulkan/bin/audiocpp_cli',ROOT/'patches/audio-cpp-external-latents.patch',ROOT/'config/auk-external-latents.json')
        self.generator_file='auk-flash-f16.gguf' if quality=='balanced' else 'auk-flash-q8_0.gguf'
        self.weight_format='generator_F16_qwen_Q8_0' if quality=='balanced' else 'generator_Q8_0_qwen_Q8_0'
        assignments=assignments or {}
        for key,value in assignments.items():
            allowed=['CPU','GPU','HYBRID'] if key=='vae_encoder' else ['GPU','VULKAN']
            if key not in ['vae_encoder','qwen','generator','vae_decoder'] or value not in allowed:raise ValueError(f'Unverified Vulkan assignment {key}={value}')
        self.external=assignments.get('vae_encoder','GPU' if profile in ['gpu','gpu-prioritized'] else 'HYBRID')
        self.encoder=None;self.process_handle=None
        if self.external=='HYBRID':self.encoder=Encoder('hybrid',npu_start=15 if profile=='npu-prioritized' else 17)
        elif self.external=='GPU':self.encoder=Encoder('gpu')
        elif self.external=='CPU':
            from auk.model.vae.bigvgan_flow_vae import Encoder as TorchEncoder
            from safetensors.torch import load_file
            self.encoder=TorchEncoder(out_channels=64,use_vae=True,down_sample_factors=[2,2,2,3,4,5]).eval()
            state=load_file(ROOT/'models/AuK-Flash/vae.safetensors');self.encoder.load_state_dict({k.removeprefix('audio_encoder.'):v for k,v in state.items() if k.startswith('audio_encoder.')},strict=True)
        with safe_open(ROOT/'models/AuK-Flash/vae.safetensors',framework='np') as weights:
            self.mean=torch.from_numpy(weights.get_tensor('global_mean').copy());self.variance=torch.from_numpy(weights.get_tensor('global_log_std').copy())
        if not torch.isfinite(self.variance).all() or not (self.variance>0).all():raise RuntimeError('Invalid trained latent normalization')
        self.devices={'qwen_audio_tower':'Vulkan0','qwen_language_and_fusion':'Vulkan0','generator':'Vulkan0','vae_decoder':'Vulkan0','vae_encoder':'CPU' if self.external=='CPU' else self.encoder.placements}

    def latents(self,waveform,seed):
        torch.manual_seed(seed)
        with torch.inference_mode():
            stats=self.encoder(torch.from_numpy(waveform[None,None]))
            mean,log_std=stats.chunk(2,1)
            latents=(mean+torch.randn_like(mean)*torch.exp(log_std)).transpose(1,2)
            latents=(latents-self.mean)/torch.sqrt(self.variance)
        result=latents.contiguous().numpy().astype('<f4')
        if not np.isfinite(result).all() or result.shape!=(1,250,64):raise RuntimeError('Invalid external reference latents')
        return result

    def run(self,samples,sample_rate,instruction,seed,spans,cache,resume=False,progress=None,cancel=None):
        def emit(event):
            if progress is not None:progress(event)
            else:print(json.dumps(event),file=sys.stderr,flush=True)
        check_cancel(cancel)
        executable=ROOT/'build/audio-vulkan/bin/audiocpp_cli'
        if not executable.exists():raise FileNotFoundError('Build the optional Vulkan runtime with scripts/setup_vulkan.py')
        raw=cache/'vulkan-output';inputs=cache/'vulkan-input';raw.mkdir(exist_ok=True);inputs.mkdir(exist_ok=True)
        pending=[];requests=[];started=time.perf_counter()
        for index,(start,end) in enumerate(spans):
            check_cancel(cancel)
            if resume and load_chunk(cache/f'{index:06}.wav',cache/f'{index:06}.json',sample_rate,end-start,seed+index) is not None:continue
            block=np.pad(samples[start:end],(0,120000-(end-start))).astype(np.float32)
            path=(inputs/f'{index:06}.wav').resolve();sf.write(path,block,24000,subtype='FLOAT')
            options={'seed':str(seed+index)};encoder_seconds=0
            if self.encoder is not None:
                begin=time.perf_counter();latent=self.latents(block,seed+index);encoder_seconds=time.perf_counter()-begin
                latent_path=(inputs/f'{index:06}.f32').resolve();latent.tofile(latent_path);options['reference_latents_f32']=str(latent_path)
            generator=torch.Generator(device='cpu').manual_seed(seed+index)
            noise=torch.randn((1,250,64),generator=generator,dtype=torch.float32).numpy().astype('<f4')
            noise_path=(inputs/f'{index:06}-target-noise.f32').resolve();noise.tofile(noise_path);options['target_noise_f32']=str(noise_path)
            requests.append(dict(id=f'{index:06}',text=instruction[index] if isinstance(instruction,list) else instruction,audio=str(path),options=options))
            # Uncommitted native files are not recoverable chunks. Remove them
            # before launch so polling cannot mistake a prior run for new work.
            (raw/f'{index:06}.wav').unlink(missing_ok=True)
            pending.append((index,start,end,encoder_seconds))
            emit(dict(event='reference_prepared',chunk=index+1,total=len(spans),devices=self.devices))
        if not requests:return
        sequence=cache/'vulkan-requests.json';sequence.write_text(json.dumps(requests,indent=2)+'\n')
        log=cache/'vulkan-framework.log';stdout=cache/'vulkan.stdout';stderr=cache/'vulkan.stderr'
        command=[str(executable),'--task','gen','--family','auk','--model',str(ROOT/'models/AuK-GGUF'/self.generator_file),'--model-spec-override',str(ROOT/'config/auk-external-latents.json'),'--backend','vulkan','--device','0','--threads','6','--session-option','auk.variant=flash','--session-option','auk.model_gguf='+self.generator_file,'--session-option','auk.qwen_gguf=qwen2.5-omni-3b-q8_0.gguf','--request-sequence',str(sequence.resolve()),'--out-dir',str(raw.resolve()),'--batch-manifest-out',str((cache/'vulkan-manifest.json').resolve()),'--log-file',str(log.resolve())]
        environment=dict(os.environ);environment['VK_DRIVER_FILES']='/usr/share/vulkan/icd.d/intel_icd.x86_64.json';environment['GGML_VK_VISIBLE_DEVICES']='0'
        with stdout.open('w') as out,stderr.open('w') as err:
            self.process_handle=subprocess.Popen(command,stdout=out,stderr=err,env=environment)
            try:
                previous=time.perf_counter();observed_times=[]
                for request_index,(index,start,end,encoder_seconds) in enumerate(pending):
                    path=raw/f'{index:06}.wav'
                    while True:
                        check_cancel(cancel)
                        try:
                            y,sr=sf.read(path,dtype='float32')
                            if sr==24000 and y.ndim==1 and len(y)==120000 and np.isfinite(y).all():break
                        except (OSError,RuntimeError):pass
                        if self.process_handle.poll() is not None:raise RuntimeError('Vulkan batch failed: '+stderr.read_text()[-4000:])
                        time.sleep(.2)
                    y=y[:end-start];destination=cache/f'{index:06}.wav';temporary=destination.with_suffix('.tmp.wav');sf.write(temporary,y,24000,subtype='FLOAT');temporary.replace(destination)
                    now=time.perf_counter();report=dict(seed=seed+index,devices=self.devices,inference_seconds=now-previous,encoder_seconds=encoder_seconds,backend='vulkan',weight_format=self.weight_format,rng='torch_cpu',audio_sha256=hashlib.sha256(destination.read_bytes()).hexdigest());previous=now
                    component_seconds=native_component_seconds(log.read_text(),request_index);component_seconds['vae_encoder_external']=encoder_seconds
                    report['component_seconds']=component_seconds;observed_times.append(report['inference_seconds'])
                    metadata=cache/f'{index:06}.json';partial=metadata.with_suffix('.json.part');partial.write_text(json.dumps(report,indent=2)+'\n');partial.replace(metadata)
                    emit(dict(event='vulkan_chunk_complete',completed=index+1,total=len(spans),elapsed_seconds=now-started,estimated_remaining_seconds=float(np.median(observed_times[-5:]))*(len(pending)-request_index-1),eta_basis='observed chunk wall times',devices=self.devices))
                code=self.process_handle.wait(timeout=30)
                if code:raise RuntimeError('Vulkan batch returned '+str(code)+': '+stderr.read_text()[-4000:])
                if 'Intel(R) Graphics (MTL)' not in stderr.read_text():raise RuntimeError('Physical Meteor Lake Vulkan device was not verified')
                if self.encoder is not None and 'reference_encoder_external' not in log.read_text():raise RuntimeError('External reference encoder execution was not verified')
                if 'target_noise_external' not in log.read_text():raise RuntimeError('CPU reference noise handoff was not verified')
            finally:self.close()

    def close(self):
        if self.process_handle is not None and self.process_handle.poll() is None:
            self.process_handle.send_signal(signal.SIGINT)
            try:self.process_handle.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process_handle.kill();self.process_handle.wait()
