"""Resolve requested profiles before loading any trained models."""
CPU_PROFILES={'cpu','cpu-reference','lowest-memory'}


def resolve_selection(config,*,device=None,gpu_backend=None,quality=None,seed=None):
    device=device or config.get('profile','hybrid')
    configured_backend=config.get('gpu_backend','openvino')
    backend=gpu_backend or ('openvino' if device in CPU_PROFILES or quality=='reference' else configured_backend)
    if quality is None:
        if device in CPU_PROFILES:quality='reference'
        elif backend==configured_backend:quality=config.get('quality','reference' if backend=='openvino' else 'compact')
        else:quality='reference' if backend=='openvino' else 'compact'
    if device in CPU_PROFILES and (backend!='openvino' or quality!='reference'):
        raise ValueError('CPU profiles require the original reference quality and CPU engine (omit --gpu-backend vulkan)')
    if backend=='vulkan' and quality=='reference':
        raise ValueError('Vulkan supports compact/balanced quality; use --gpu-backend openvino for FP32 reference quality')
    return dict(device=device,gpu_backend=backend,quality=quality,seed=seed if seed is not None else config.get('seed',42))
