"""Extract explicitly logged native timings without inventing missing stages."""
import re


def native_component_seconds(log, request_index):
    stages={
        'audio_frontend_ms':'audio_preprocess_cpu',
        'audio_encoder_ms':'qwen_audio_tower',
        'reference_resample_ms':'reference_resample_cpu',
        'text_encoder_ms':'qwen_language_and_fusion',
        'flow_ms':'generator',
        'vae_decoder_ms':'vae_decoder',
    }
    result={}
    for stage,name in stages.items():
        values=re.findall(r'auk\.stage\.'+stage+r' ([\d.eE+-]+)',log)
        result[name]=float(values[request_index])/1000 if request_index<len(values) else None
    return result
