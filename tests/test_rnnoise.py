import threading
import unittest
from pathlib import Path
import numpy as np
from scipy.signal import correlate,correlation_lags
from auk_local.cancellation import CancelledError
from auk_local.rnnoise import denoise,denoise_file,ROOT

@unittest.skipUnless((ROOT/'.local/rnnoise/lib/librnnoise.so').exists(),'optional RNNoise library is not installed')
class RNNoiseTests(unittest.TestCase):
    def test_rate_duration_reproducibility_and_original_buffer(self):
        rate=44100;t=np.arange(50003)/rate;x=(.1*np.sin(2*np.pi*(130*t+30*t*t))).astype(np.float32);before=x.copy()
        a,report=denoise(x,rate);b,_=denoise(x,rate)
        self.assertEqual(a.shape,x.shape);self.assertTrue(np.isfinite(a).all());np.testing.assert_array_equal(x,before);np.testing.assert_array_equal(a,b)
        self.assertFalse(report['native_auk']);self.assertEqual(report['devices'],{'rnnoise':'CPU'})
    def test_algorithm_delay_is_compensated(self):
        rate=48000;t=np.arange(2*rate)/rate;x=(.2*np.sin(2*np.pi*(120*t+50*t*t))*(.6+.4*np.sin(2*np.pi*4*t))).astype(np.float32)
        y,_=denoise(x,rate);corr=correlate(y,x,mode='full',method='fft');lags=correlation_lags(len(y),len(x));selection=abs(lags)<1500
        lag=int(lags[selection][np.argmax(corr[selection])]);self.assertLessEqual(abs(lag),48)
    def test_cancellation_and_overwrite_are_explicit(self):
        event=threading.Event();event.set()
        with self.assertRaises(CancelledError):denoise(np.zeros(480),48000,cancel=event)
        with self.assertRaises(ValueError):denoise_file('same.wav','same.wav')
