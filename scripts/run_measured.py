#!/usr/bin/env python3
"""Run a command with whole-system memory guard, telemetry and cancellation."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import psutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.telemetry import DeviceTelemetry

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--report',required=True)
p.add_argument('--min-available-gib',type=float,default=1.5)
p.add_argument('command',nargs=argparse.REMAINDER)
a=p.parse_args();cmd=a.command[1:] if a.command[:1]==['--'] else a.command
if not cmd:p.error('command required')
start=time.monotonic();samples=[];reason=None;device_telemetry=DeviceTelemetry();observed={}
proc=subprocess.Popen(cmd,start_new_session=True)
try:
    root=psutil.Process(proc.pid)
    while proc.poll() is None:
        mem=psutil.virtual_memory();swap=psutil.swap_memory()
        processes=[root]+root.children(recursive=True)
        rss=0;cpu=0
        active_ids=[]
        for process in processes:
            try:
                process=observed.setdefault(process.pid,process)
                rss+=process.memory_info().rss;cpu+=process.cpu_percent();active_ids.append(process.pid)
            except psutil.NoSuchProcess:pass
        samples.append(dict(seconds=time.monotonic()-start,rss_bytes=rss,available_bytes=mem.available,system_used_bytes=mem.total-mem.available,system_nonfree_bytes=mem.total-mem.free,system_cache_bytes=mem.cached,system_total_bytes=mem.total,swap_used_bytes=swap.used,process_cpu_percent=cpu,**device_telemetry.sample(active_ids)))
        if mem.available<a.min_available_gib*2**30:
            reason='system memory safety threshold';os.killpg(proc.pid,signal.SIGTERM);break
        time.sleep(1)
except KeyboardInterrupt:
    reason='cancelled';os.killpg(proc.pid,signal.SIGTERM)
finally:
    try:code=proc.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);code=proc.wait()
    Path(a.report).write_text(json.dumps(dict(command=cmd,exit_code=code,reason=reason,total_seconds=time.monotonic()-start,samples=samples),indent=2)+'\n')
raise SystemExit(code if code>=0 else 128-code)
