import tempfile
import unittest
from pathlib import Path
from auk_local.telemetry import DeviceTelemetry

class TelemetryTests(unittest.TestCase):
    def test_duplicate_descriptors_do_not_double_gpu_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);clock=[0.]
            fd=root/'proc/7/fdinfo';fd.mkdir(parents=True)
            busy=root/'sys/class/accel/accel0/device/npu_busy_time_us';busy.parent.mkdir(parents=True)
            def write(gpu,npu):
                busy.write_text(str(npu))
                for name in ['3','4']:(fd/name).write_text(f'drm-driver: i915\ndrm-client-id: 15\ndrm-engine-render: {gpu} ns\n')
            write(100000000,1000);meter=DeviceTelemetry(root,lambda:clock[0]);first=meter.sample([7])
            self.assertIsNone(first['gpu_utilization'])
            write(600000000,251000);clock[0]=1.;second=meter.sample([7])
            self.assertEqual(second['gpu_utilization'],{'render':50.})
            self.assertEqual(second['npu_utilization'],25.)
            write(600000000,0);clock[0]=2.;self.assertIsNone(meter.sample([7])['npu_utilization'])

    def test_missing_counters_are_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            meter=DeviceTelemetry(Path(directory));meter.sample([123]);sample=meter.sample([123])
            self.assertIsNone(sample['gpu_utilization']);self.assertIsNone(sample['npu_utilization'])
            self.assertIsNone(sample['gpu_telemetry_source']);self.assertIsNone(sample['npu_telemetry_source'])
