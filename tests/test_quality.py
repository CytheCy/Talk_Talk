import unittest
import numpy as np
from auk_local.quality import intelligibility,boundary_discontinuity

class QualityTests(unittest.TestCase):
    def test_missing_reference_and_seams_are_explicit(self):
        result=intelligibility(np.zeros(16000),np.zeros(16000),16000)
        self.assertIsNone(result['stoi'])
        self.assertIsNone(boundary_discontinuity(np.zeros(16000),16000)['max_adjacent_difference_at_seam'])
        self.assertEqual(boundary_discontinuity(np.zeros(80000),16000)['seams'],0)
        with self.assertRaises(ValueError):intelligibility(np.ones(10),np.ones(11),16000)
    def test_localized_boundary_jump_is_detected(self):
        signal=np.zeros(160000);signal[76000:]=1
        report=boundary_discontinuity(signal,16000)
        self.assertEqual(report['seams'],2);self.assertEqual(report['max_adjacent_difference_at_seam'],1)
