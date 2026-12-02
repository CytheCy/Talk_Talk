import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np,soundfile as sf
from auk_local.recovery import load_chunk

class RecoveryTests(unittest.TestCase):
    def test_incomplete_or_corrupt_chunks_are_recomputed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'chunk.wav';meta=p.with_suffix('.json')
            self.assertIsNone(load_chunk(p,meta,24000,100,42))
            sf.write(p,np.zeros(100,np.float32),24000)
            meta.write_text('{')
            self.assertIsNone(load_chunk(p,meta,24000,100,42))
            r=dict(seed=42,devices={'generator':'GPU'},audio_sha256=hashlib.sha256(p.read_bytes()).hexdigest());meta.write_text(json.dumps(r))
            self.assertIsNotNone(load_chunk(p,meta,24000,100,42))
            self.assertIsNone(load_chunk(p,meta,24000,99,42))
            self.assertIsNone(load_chunk(p,meta,24000,100,43))
            sf.write(p,np.ones(100,np.float32)*.1,24000)
            self.assertIsNone(load_chunk(p,meta,24000,100,42))
