"""Read kernel counters; unavailable counters remain explicit null values."""
from pathlib import Path
import re
import time


class DeviceTelemetry:
    def __init__(self, root=Path('/'), clock=time.monotonic):
        self.root = Path(root)
        self.clock = clock
        self.previous = None

    def _integer(self, path):
        try:
            return int((self.root / path).read_text().strip())
        except (OSError, ValueError):
            return None

    def sample(self, process_ids):
        now = self.clock()
        npu = self._integer('sys/class/accel/accel0/device/npu_busy_time_us')
        clients = {}
        for pid in process_ids:
            try:
                files = list((self.root / f'proc/{pid}/fdinfo').iterdir())
            except OSError:
                continue
            for file in files:
                try:
                    data = file.read_text()
                except OSError:
                    continue
                if 'drm-driver:\ti915' not in data and not re.search(r'drm-driver:\s+(?:i915|xe)\b', data):
                    continue
                match = re.search(r'drm-client-id:\s+(\d+)', data)
                if not match:
                    continue
                for engine, value in re.findall(r'drm-engine-([\w-]+):\s+(\d+)\s+ns\b', data):
                    key = (match.group(1), engine)
                    clients[key] = max(clients.get(key, 0), int(value))
        gpu_utilization = None
        npu_utilization = None
        if self.previous is not None:
            before, old_npu, old_clients = self.previous
            elapsed = now - before
            if elapsed > 0:
                if npu is not None and old_npu is not None and npu >= old_npu:
                    npu_utilization = 100 * (npu - old_npu) / (elapsed * 1e6)
                if clients:
                    gpu_utilization = {}
                    for key, value in clients.items():
                        delta = value - old_clients.get(key, 0)
                        if delta >= 0:
                            engine = key[1]
                            gpu_utilization[engine] = gpu_utilization.get(engine, 0) + 100 * delta / (elapsed * 1e9)
        self.previous = (now, npu, clients)
        return dict(
            gpu_utilization=gpu_utilization,
            gpu_utilization_scope='sum of supervised process DRM engine times; percent per engine',
            gpu_telemetry_source='proc_fdinfo_i915_or_xe' if clients else None,
            npu_utilization=npu_utilization,
            npu_utilization_scope='whole device busy time; includes other applications',
            npu_telemetry_source='sysfs_npu_busy_time_us' if npu is not None else None,
            npu_busy_time_us=npu,
            npu_frequency_mhz=self._integer('sys/class/accel/accel0/device/npu_current_frequency_mhz'),
            npu_memory_bytes=self._integer('sys/class/accel/accel0/device/npu_memory_utilization'),
            gpu_frequency_mhz=self._integer('sys/class/drm/card1/gt/gt0/rps_act_freq_mhz'),
        )
