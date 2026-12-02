#!/usr/bin/env python3
"""Isolated explicit-device operator checks. Synthetic results are not AuK validation."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
import openvino as ov
from openvino import opset13 as op

CASES = ['matmul', 'conv1d', 'deconv1d', 'deconv2d_equivalent', 'layernorm', 'rmsnorm',
         'softmax', 'attention', 'rope', 'activations', 'reshape_transpose', 'gather', 'scatter', 'int8_weights', 'int4_weights']


def graph(case, dtype, dynamic):
    rng = np.random.default_rng(123)
    dt = np.float16 if dtype == 'fp16' else np.float32
    shape = [1, 64, 256]
    x = op.parameter([-1, -1, 256] if dynamic else shape, dt)
    data = rng.normal(0, .1, shape).astype(dt)
    c = lambda a: op.constant(np.array(a, dtype=dt))
    axes = op.constant(np.array([-1], np.int64))
    if case == 'matmul':
        y = op.matmul(x, c(rng.normal(0, .1, [256, 1536])), False, False)
    elif case in ('conv1d', 'deconv1d', 'deconv2d_equivalent'):
        w = rng.normal(0, .1, [64, 64, 3]).astype(dt)
        if case == 'conv1d':
            y = op.convolution(x, c(w), [1], [1], [1], [1])
        elif case == 'deconv1d':
            y = op.convolution_backprop_data(x, c(w), [2], pads_begin=[1], pads_end=[1], dilations=[1])
        else:
            # Exact spatial lifting: [N,C,T] -> [N,C,1,T].
            z = op.unsqueeze(x, op.constant(np.array([2], np.int64)))
            z = op.convolution_backprop_data(z, c(w[:, :, None, :]), [1, 2], pads_begin=[0, 1], pads_end=[0, 1], dilations=[1, 1])
            y = op.squeeze(z, op.constant(np.array([2], np.int64)))
    elif case in ('layernorm', 'rmsnorm'):
        z = op.subtract(x, op.reduce_mean(x, axes, True)) if case == 'layernorm' else x
        y = op.divide(z, op.sqrt(op.add(op.reduce_mean(op.multiply(z, z), axes, True), c(1e-5))))
    elif case == 'softmax':
        y = op.softmax(x, -1)
    elif case == 'attention':
        z = op.transpose(op.reshape(x,op.constant(np.array([1,64,4,64],np.int64)),False),op.constant(np.array([0,2,1,3],np.int64)))
        y = op.matmul(op.softmax(op.multiply(op.matmul(z,z,False,True),c(1/8)), -1), z,False,False)
    elif case == 'rope':
        z = op.reshape(x, op.constant(np.array([1,64,128,2],np.int64)), False)
        a = op.gather(z, op.constant(0), op.constant(-1))
        b = op.gather(z, op.constant(1), op.constant(-1))
        y = op.concat([op.unsqueeze(op.subtract(op.multiply(a,c(.8)),op.multiply(b,c(.6))),axes), op.unsqueeze(op.add(op.multiply(a,c(.6)),op.multiply(b,c(.8))),axes)],-1)
    elif case == 'activations':
        y = op.add(op.gelu(x,'erf'),op.add(op.swish(x,c(1)),op.multiply(op.sin(x),op.sin(x))))
    elif case == 'reshape_transpose':
        y = op.transpose(op.reshape(x,op.constant(np.array([1,64,4,64],np.int64)),False),op.constant(np.array([0,2,1,3],np.int64)))
    elif case == 'gather':
        y = op.gather(x,op.constant(np.array([0,2,4],np.int64)),op.constant(1))
    elif case == 'scatter':
        y = op.scatter_update(x,op.constant(np.array([0,2],np.int64)),c(np.zeros([1,2,256])),op.constant(1))
    else:
        # Weight storage test; this does not claim native integer arithmetic.
        bits = 4 if case == 'int4_weights' else 8
        values = rng.integers(-2**(bits-1),2**(bits-1),[256,256],dtype=np.int8)
        w = ov.Tensor(ov.Type.i4 if bits == 4 else ov.Type.i8,[256,256])
        if bits == 4:
            flat = values.reshape(-1).astype(np.uint8) & 15
            w.data[:] = flat[::2] | (flat[1::2] << 4)
        else:
            w.data[:] = values
        y = op.matmul(x,op.multiply(op.convert(op.constant(w),ov.Type.f16 if dt == np.float16 else ov.Type.f32),c(.01)),False,False)
    return ov.Model([y],[x]),data


def run(args):
    model,data = graph(args.case,args.dtype,args.dynamic)
    core = ov.Core()
    reference_model,_ = graph(args.case,args.dtype,args.dynamic)
    reference = core.compile_model(reference_model,'CPU',{'INFERENCE_PRECISION_HINT':'f32'})([data])[0].copy()
    start = time.perf_counter()
    compiled = core.compile_model(model,args.device)
    compilation = time.perf_counter()-start
    devices = compiled.get_property('EXECUTION_DEVICES')
    devices = [devices] if isinstance(devices,str) else list(devices)
    if not devices or any(d.split('.')[0] != args.device for d in devices):
        raise RuntimeError(f'Unexpected execution devices {devices}')
    times=[]
    for _ in range(6):
        start=time.perf_counter();out=compiled([data])[0].copy();times.append(time.perf_counter()-start)
    error=np.abs(out.astype(np.float32)-reference.astype(np.float32))
    ok=bool(np.isfinite(out).all() and np.allclose(out,reference,rtol=.03,atol=.03))
    maps = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '.so' in line})
    return dict(passed=ok,execution_devices=devices,compile_seconds=compilation,cold_seconds=times[0],warm_median_seconds=float(np.median(times[1:])),max_abs_error=float(error.max()),rmse=float(np.sqrt((error**2).mean())),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,loaded_libraries=maps,system_memory=Path('/proc/meminfo').read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['CPU','GPU','NPU'])
    p.add_argument('--case',choices=CASES)
    p.add_argument('--dtype',choices=['fp32','fp16'],default='fp32')
    p.add_argument('--dynamic',action='store_true')
    p.add_argument('--output',default='artifacts/capabilities.json')
    a=p.parse_args()
    if a.case:
        print(json.dumps(run(a)));return
    records=[]
    for device in ([a.device] if a.device else ['CPU','GPU','NPU']):
        for dtype in ['fp32','fp16']:
            for case in CASES:
                for dynamic in [False,True]:
                    cmd=[sys.executable,__file__,'--device',device,'--case',case,'--dtype',dtype]+(['--dynamic'] if dynamic else [])
                    entry=dict(device=device,case=case,dtype=dtype,dynamic=dynamic)
                    try:
                        result=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
                        entry.update(exit_code=result.returncode,stderr=result.stderr)
                        try:entry['result']=json.loads(result.stdout)
                        except ValueError:entry['stdout']=result.stdout
                    except subprocess.TimeoutExpired:entry['error']='120-second timeout'
                    records.append(entry)
                    Path(a.output).write_text(json.dumps(records,indent=2)+'\n')
                    print(device,dtype,case,dynamic,entry.get('result',{}).get('passed',False),flush=True)

if __name__ == '__main__':main()
