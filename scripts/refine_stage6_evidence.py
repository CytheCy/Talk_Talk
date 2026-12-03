"""Evaluate controlled-speech presets against actual cached Silero activity."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auk_local.leveling import *
from auk_local.pipeline import atomic_json
out=Path('artifacts/stage6');vad=json.loads((out/'controlled-vad.json').read_text())
source=next(json.loads(p.read_text()) for p in (out/'controlled-edited').glob('*/manifest.json') if json.loads(p.read_text())['source_hash']==vad['source_id'])
result={}
for name,settings in PRESETS.items():
    m=render(source,out/'validated-preset-comparison',Settings(**settings),vad)
    a=m['input_measurements'];b=m['output_measurements'];print(name,a['speech_variation_db'],b['speech_variation_db'],b['integrated_lufs'],b['true_peak_db'],flush=True)
    result[name]=m
atomic_json(out/'speech-preset-results.json',result)
