"""Validate completed audio chunks before resuming an interrupted edit."""
import hashlib,json
from pathlib import Path
import numpy as np,soundfile as sf

def load_chunk(path,metadata,sample_rate,samples,seed):
    try:
        report=json.loads(Path(metadata).read_text())
        y,sr=sf.read(path,dtype='float32')
        if sr!=sample_rate or y.ndim!=1 or len(y)!=samples or not np.isfinite(y).all():return None
        if report.get('seed')!=seed or 'devices' not in report:return None
        expected=report.get('audio_sha256')
        if expected and hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:return None
        return y,report
    except (OSError,ValueError,RuntimeError):return None
