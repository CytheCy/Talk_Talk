# Local AuK on Intel hardware

Stage 1 evidence and the incremental inference plan are in [the feasibility report](docs/stage-1-feasibility.md).

The target machine has a Core Ultra 7 155U and Intel AI Boost NPU. The installed NPU compiler is incompatible with the driver API, OpenVINO cannot enumerate the GPU, and the inspected audio.cpp AuK session rejects CPU execution. Functional AuK inference has not yet been demonstrated.

Run the explicit-device runtime checks with:

```bash
python3 scripts/probe_runtime.py
```

Results are saved in `artifacts/runtime-probe.json`. Synthetic runtime tests do not establish AuK component compatibility. Source checkouts are in `upstream/`; model manifests and checkpoint headers are in `artifacts/model-metadata/`. Full model weights have not been downloaded.
