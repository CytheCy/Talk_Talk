"""Run with .venv-pauses/bin/python; deterministic audio and real local model init."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tempfile
import unittest
from dataclasses import asdict
import numpy as np
import soundfile as sf
from auk_local.pipeline import audio_info,Event,fingerprint
from auk_local.vad import SileroOnnx,analyze,verify
from auk_local.pause_preview import render

class Runtime(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.path=self.root/'audio.wav';sf.write(self.path,np.zeros((44100*4,2)),44100);self.source=audio_info(self.path)
    def test_real_model_init_reset_and_offline(self):
        m=SileroOnnx();self.assertEqual(m.session.get_providers(),['CPUExecutionProvider'])
        a=m.score(np.zeros(512));m.reset();self.assertEqual(a,m.score(np.zeros(512)))
        with self.assertRaises(ValueError):m.score(np.zeros(511))
    def test_integrity(self):
        with self.assertRaises(ValueError):verify(self.path)
    def test_resampling_and_chunk_boundaries(self):
        class Provider:
            sample_rate=16000;window_samples=512
            def reset(self):self.count=0
            def score(self,a):
                assert len(a)==512;self.count+=1;return .7
        p=Provider();result=analyze(self.path,self.source,p)
        self.assertEqual(p.count,125);self.assertEqual(result['frames'][-1][1],4.)
        self.assertAlmostEqual(result['frames'][2][0],.064)
        self.assertEqual(fingerprint(self.path),self.source['id'])
    def test_cancellation(self):
        with self.assertRaises(InterruptedError):analyze(self.path,self.source,SileroOnnx(),cancelled=lambda:True)
    def test_multiple_overlapping_preview_cuts(self):
        e=Event(self.source['id'],'Between words',1,3,stage='pauses',target_duration=.4,action='Shorten Pause',removal_intervals=[[1.2,1.8],[1.5,2.1]])
        f=Event(self.source['id'],'Between words',2.5,3,stage='pauses',target_duration=.2,action='Shorten Pause',removal_intervals=[[2.6,2.9]])
        output=self.root/'multi.wav'
        render(dict(source=self.source,events=[asdict(e),asdict(f)]),output)
        self.assertAlmostEqual(sf.info(output).duration,2.8,places=4)
    def test_preview_exact_duration_multiple_and_hash(self):
        e=Event(self.source['id'],'Between words',1,2,stage='pauses',target_duration=.4,action='Shorten Pause',removal_intervals=[[1.2,1.8]])
        output=self.root/'preview.wav';stats=render(dict(source=self.source,events=[asdict(e)],shortened=True),output)
        self.assertAlmostEqual(sf.info(output).duration,2.9,places=4);self.assertEqual(stats['fade_overlap'],0)
        render(dict(source=self.source,events=[asdict(e)],shortened=False),output);self.assertEqual(sf.info(output).duration,3.5)
        self.assertEqual(fingerprint(self.path),self.source['id'])
        with self.assertRaises(ValueError):render(dict(source=self.source,events=[asdict(e)]),self.path)

if __name__=='__main__':unittest.main()
