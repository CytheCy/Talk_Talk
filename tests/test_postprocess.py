import unittest
import numpy as np
from auk_local.postprocess import original_phase

class OriginalPhaseTests(unittest.TestCase):
    def test_identity_and_short_audio(self):
        rng=np.random.default_rng(7)
        for length in [1,300,4000,250000]:
            with self.subTest(length=length):
                x=rng.normal(0,.1,length).astype(np.float32)
                np.testing.assert_allclose(original_phase(x,x,24000),x,rtol=1e-4,atol=2e-7)

    def test_silent_estimate_retains_configured_original_carrier(self):
        x=np.random.default_rng(8).normal(0,.1,20000).astype(np.float32)
        y=original_phase(x,np.zeros_like(x),16000,strength=.8)
        np.testing.assert_allclose(y,x*.2,rtol=1e-4,atol=2e-7)
        np.testing.assert_array_equal(original_phase(x,np.zeros_like(x),16000,strength=0),x)

    def test_invalid_requests_fail(self):
        for x,y,rate,strength in [(np.ones(2),np.ones(3),16000,.8),(np.array([np.nan]),np.ones(1),16000,.8),(np.ones(2),np.ones(2),16000,1.1)]:
            with self.assertRaises(ValueError):original_phase(x,y,rate,strength)
