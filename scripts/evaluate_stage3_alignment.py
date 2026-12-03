"""Install pinned optional English models and measure local CPU alignment."""
import json
from pathlib import Path
import sys
import time
import resource
from dataclasses import asdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.alignment_provider import install, load
from auk_local.pipeline import atomic_json
import torch
torch.set_num_threads(4)
install(lambda **d: print(d,flush=True))
aligner=load()
source=json.loads(Path('artifacts/stage3/small-ct2.json').read_text())
started=time.monotonic()
result=aligner.align('artifacts/reference/input-15s.wav',source['text'],language='en')
atomic_json('artifacts/stage3/alignment.json',dict(seconds=time.monotonic()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,words=[asdict(w) for w in result.words]))
