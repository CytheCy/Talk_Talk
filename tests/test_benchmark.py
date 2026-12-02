import unittest
from auk_local.benchmark import summarize

class BenchmarkTests(unittest.TestCase):
    def test_single_chunk_never_claims_warm_or_quality_validation(self):
        edit=dict(chunks=[dict(inference_seconds=10,devices={'generator':'Vulkan0'})],total_seconds=12,samples=120000,sample_rate=24000,gpu_backend='vulkan')
        telemetry=dict(total_seconds=15,samples=[dict(system_used_bytes=100,rss_bytes=50,swap_used_bytes=20),dict(system_used_bytes=200,rss_bytes=80,swap_used_bytes=25)])
        report=summarize(edit,telemetry)
        self.assertIsNone(report['warm_chunk_median_seconds']);self.assertEqual(report['real_time_factor'],3)
        self.assertTrue(report['numerical_or_audio_quality_not_evaluated']);self.assertEqual(report['swap_growth_bytes'],5)
        self.assertEqual(report['actual_devices'],{'generator':'Vulkan0'})
