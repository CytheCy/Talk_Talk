import unittest
import numpy as np
from auk_local.audio import windows,stitch

class ChunkTests(unittest.TestCase):
    def test_identity_reconstruction(self):
        rng=np.random.default_rng(42)
        for length in [1,119999,120000,360000,720000,1440000,7200000,21600000,43200000]:
            with self.subTest(length=length):
                x=rng.normal(0,.1,length).astype(np.float32)
                pieces=[(start,x[start:end]) for start,end in windows(length,120000,12000)]
                np.testing.assert_array_equal(stitch(pieces,length,12000),x)
    def test_missing_coverage_rejected(self):
        with self.assertRaises(ValueError):stitch([(1,np.ones(4))],5,1)
    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):list(windows(10,5,5))

if __name__=='__main__':unittest.main()
