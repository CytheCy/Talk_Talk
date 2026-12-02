import unittest
from auk_local.reporting import native_component_seconds

class ReportingTests(unittest.TestCase):
    def test_requests_are_not_conflated_and_missing_is_unknown(self):
        log='[TIMING] auk.stage.flow_ms 1200.5\n[TIMING] auk.stage.vae_decoder_ms 300\n[TIMING] auk.stage.flow_ms 900\n'
        a=native_component_seconds(log,0);b=native_component_seconds(log,1)
        self.assertEqual(a['generator'],1.2005);self.assertEqual(b['generator'],.9)
        self.assertEqual(a['vae_decoder'],.3);self.assertIsNone(b['vae_decoder'])
        self.assertIsNone(a['qwen_audio_tower'])
