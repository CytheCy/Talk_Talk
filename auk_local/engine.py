from pathlib import Path
import json
import time
import numpy as np
import torch
import openvino as ov
from auk.infer.infer_auk import AukInfer

ROOT=Path(__file__).resolve().parents[1]

class LocalAukInfer(AukInfer):
    def _load_ema_weights(self,model,ckpt_path):
        # Safetensors maps original weights; assign avoids a second full copy.
        from safetensors.torch import load_file
        state=load_file(ckpt_path,device='cpu')
        missing,unexpected=model.load_state_dict(state,strict=False,assign=True)
        if unexpected or any(not k.startswith('text_encoder.') for k in missing):
            raise RuntimeError(f'Checkpoint mismatch: {missing}, {unexpected}')

class Encoder(torch.nn.Module):
    def __init__(self,profile):
        super().__init__();self.compiled=[];self.placements=[]
        core=ov.Core();folder=ROOT/'artifacts/trained-encoder'
        if profile=='gpu':
            self.compiled=[core.compile_model(str(folder/'encoder.xml'),'GPU',{'INFERENCE_PRECISION_HINT':'f32'})]
            self.placements=[dict(stage='complete',device='GPU')]
        else:
            for i in range(21):
                if i in [1,4,7,10,13,16,19]:self.compiled.append(None);continue
                device='NPU' if i>=17 else 'GPU'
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

class Engine:
    def __init__(self,profile='cpu',capture=False):
        if profile not in ['cpu','gpu','hybrid']:raise ValueError(f'Unverified profile {profile}')
        torch.set_num_threads(6)
        self.model=LocalAukInfer(config_path=str(ROOT/'models/AuK-Flash/config.yaml'),ckpt_path=str(ROOT/'models/AuK-Flash/auk_flash.safetensors'),qwen_path=str(ROOT/'models/Qwen2.5-Omni-3B'),device='cpu',dtype='fp32')
        self.devices={'qwen':'CPU','generator':'CPU','vae_decoder':'CPU','vae_encoder':'CPU'}
        if profile!='cpu':
            encoder=Encoder(profile);self.model.vae_model.audio_encoder=encoder
            self.devices['vae_encoder']=encoder.placements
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
