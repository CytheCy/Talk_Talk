from pathlib import Path
import json
import threading
import time
import numpy as np
import torch
import openvino as ov
from auk.infer.infer_auk import AukInfer

ROOT=Path(__file__).resolve().parents[1]

_LOAD_LOCK=threading.Lock()

class LocalAukInfer(AukInfer):
    def __init__(self,*args,**kwargs):
        import auk.infer.infer_auk as upstream
        # Materialize generator weights directly from the checkpoint, avoiding
        # six GiB of random initialized storage and its copy during loading.
        original=upstream.Flux2Edit
        def meta_generator(*a,**kw):
            with torch.device('meta'):return original(*a,**kw)
        with _LOAD_LOCK:
            upstream.Flux2Edit=meta_generator
            try:super().__init__(*args,**kwargs)
            finally:upstream.Flux2Edit=original

    def _load_ema_weights(self,model,ckpt_path):
        # Safetensors maps original weights; assign avoids a second full copy.
        from safetensors.torch import load_file
        state=load_file(ckpt_path,device='cpu')
        missing,unexpected=model.load_state_dict(state,strict=False,assign=True)
        if unexpected or any(not k.startswith('text_encoder.') for k in missing):
            raise RuntimeError(f'Checkpoint mismatch: {missing}, {unexpected}')

class Encoder(torch.nn.Module):
    def __init__(self,profile,npu_start=17):
        super().__init__();self.compiled=[];self.placements=[]
        core=ov.Core();folder=ROOT/'artifacts/trained-encoder'
        if profile=='gpu':
            self.compiled=[core.compile_model(str(folder/'encoder.xml'),'GPU',{'INFERENCE_PRECISION_HINT':'f32'})]
            self.placements=[dict(stage='complete',device='GPU')]
        else:
            for i in range(21):
                if i in [1,4,7,10,13,16,19]:self.compiled.append(None);continue
                device='NPU' if i>=npu_start else 'GPU'
                model=core.compile_model(str(folder/f'stage-{i}.xml'),device,{} if device=='NPU' else {'INFERENCE_PRECISION_HINT':'f32'})
                self.compiled.append(model);self.placements.append(dict(stage=i,device=device))
        for model,placement in zip([c for c in self.compiled if c is not None],self.placements):
            devices=model.get_property('EXECUTION_DEVICES');devices=[devices] if isinstance(devices,str) else list(devices)
            if not devices or any(d.split('.')[0]!=placement['device'] for d in devices):raise RuntimeError(f'Unexpected device {devices}')
    def forward(self,x):
        if tuple(x.shape)!=(1,1,120000):raise ValueError('Verified encoder requires exactly 5 seconds at 24 kHz')
        data=x.detach().numpy()
        for model in self.compiled:
            data=np.where(data>=0,data,data*.2) if model is None else model([data])[0].copy()
        return torch.from_numpy(data)

class Generator(torch.nn.Module):
    def __init__(self,precision='f32'):
        super().__init__();self.precision=precision;self.compiled=None;self.shapes=None;self.timings=[]
    def clear_cache(self):pass
    def forward(self,**kwargs):
        if kwargs.get('cfg_infer') or kwargs.get('drop_audio_cond') or kwargs.get('drop_text'):
            raise ValueError('Only the validated Flash conditional step is supported')
        names=['x','text','time','c_mask','ref','ref_mask']
        values={n:kwargs[n].detach().contiguous().numpy() for n in names}
        shapes={n:list(v.shape) for n,v in values.items()}
        if shapes['x']!=[1,250,64] or shapes['ref']!=[1,250,64]:
            raise ValueError('Generator requires five-second windows')
        if self.shapes!=shapes:
            self.compiled=None
            core=ov.Core();model=core.read_model(ROOT/'artifacts/generator/dynamic-conv2d.xml')
            model.reshape(shapes)
            self.compiled=core.compile_model(model,'GPU',{'INFERENCE_PRECISION_HINT':self.precision,'EXECUTION_MODE_HINT':'ACCURACY'})
            devices=self.compiled.get_property('EXECUTION_DEVICES')
            devices=[devices] if isinstance(devices,str) else list(devices)
            if not devices or any(d.split('.')[0]!='GPU' for d in devices):raise RuntimeError(devices)
            self.shapes=shapes
        start=time.perf_counter();output=self.compiled(values)[0].copy();self.timings.append(time.perf_counter()-start)
        return torch.from_numpy(output)

class Engine:
    def __init__(self,profile='cpu',capture=False,assignments=None):
        aliases={'cpu-reference':'cpu','gpu-prioritized':'gpu','balanced':'hybrid','npu-prioritized':'hybrid','lowest-memory':'cpu'}
        npu_start=15 if profile=='npu-prioritized' else 17
        profile=aliases.get(profile,profile)
        assignments=assignments or {}
        allowed={'qwen':['CPU'],'vae_decoder':['CPU'],'vae_encoder':['CPU','GPU','HYBRID'],'generator':['CPU','GPU']}
        for name,device in assignments.items():
            if name not in allowed or device not in allowed[name]:raise ValueError(f'Unverified component assignment: {name}={device}')
        if profile not in ['cpu','gpu','hybrid']:raise ValueError(f'Unverified profile {profile}')
        torch.set_num_threads(6)
        self.model=LocalAukInfer(config_path=str(ROOT/'models/AuK-Flash/config.yaml'),ckpt_path=str(ROOT/'models/AuK-Flash/auk_flash.safetensors'),qwen_path=str(ROOT/'models/Qwen2.5-Omni-3B'),device='cpu',dtype='fp32')
        self.devices={'qwen':'CPU','generator':'CPU','vae_decoder':'CPU','vae_encoder':'CPU'}
        encoder_device=assignments.get('vae_encoder','CPU' if profile=='cpu' else 'GPU' if profile=='gpu' else 'HYBRID')
        generator_device=assignments.get('generator','CPU' if profile=='cpu' else 'GPU')
        if encoder_device!='CPU':
            encoder=Encoder('gpu' if encoder_device=='GPU' else 'hybrid',npu_start=npu_start);self.model.vae_model.audio_encoder=encoder
            self.devices['vae_encoder']=encoder.placements
        if generator_device=='GPU':
            if not (ROOT/'artifacts/generator/dynamic-conv2d.xml').exists():raise FileNotFoundError('Verified dynamic GPU generator export required')
            self.model.model.transformer=Generator()
            self.devices['generator']='GPU'
        if capture:
            import sys
            sys.path.insert(0,str(ROOT/'scripts'))
            from capture_generator import attach
            attach(self.model.model.transformer,ROOT/'artifacts/generator/inputs.pt')
    def edit(self,samples,sample_rate,instruction,seed=42):
        torch.manual_seed(seed)
        messages=[{'role':'user','content':[{'type':'text','text':instruction},{'type':'audio','audio':(samples,sample_rate)}]}]
        # The processor accepts audio paths; keep a temporary WAV for its separate 16 kHz path.
        import tempfile,soundfile as sf
        with tempfile.TemporaryDirectory(prefix='auk-local-') as directory:
            path=Path(directory)/'input.wav';sf.write(path,samples.T.numpy(),sample_rate,subtype='FLOAT')
            messages[0]['content'][1]['audio']=str(path)
            start=time.perf_counter()
            audio,sr=self.model.generate(messages,audio=(samples,sample_rate),gen_seconds=samples.shape[-1]/sample_rate,seed=seed)
        return audio,sr,dict(inference_seconds=time.perf_counter()-start,devices=self.devices,seed=seed)
