"""Compare the explicit NPU FFN CLI output with the matching CPU reference."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
candidate = ROOT / 'artifacts/npu-ffn-edit.wav'
reference = ROOT / 'artifacts/recordings-cpu-openvino-reference/output-5s.wav'
actual, sample_rate = sf.read(candidate, dtype='float64')
expected, reference_rate = sf.read(reference, dtype='float64')
if sample_rate != reference_rate or actual.shape != expected.shape:
    raise RuntimeError('CPU and NPU outputs have different audio geometry')
if not np.isfinite(actual).all() or not np.isfinite(expected).all():
    raise RuntimeError('Nonfinite audio')
sidecar = json.loads(candidate.with_suffix('.wav.json').read_text())
cpu_sidecar = json.loads(reference.with_suffix('.wav.json').read_text())
error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
report = {
    'sample_rate': sample_rate,
    'samples': len(actual),
    'relative_waveform_l2': error,
    'waveform_rmse': float(np.sqrt(np.mean((actual - expected) ** 2))),
    'actual_devices': sidecar['chunks'][0]['devices'],
    'npu_edit_seconds': sidecar['total_seconds'],
    'cpu_edit_seconds': cpu_sidecar['total_seconds'],
    'passed': error < 0.02,
}
(ROOT / 'artifacts/npu-ffn-edit-parity.json').write_text(
    json.dumps(report, indent=2) + '\n'
)
print(json.dumps(report))
if not report['passed']:
    raise SystemExit(1)
