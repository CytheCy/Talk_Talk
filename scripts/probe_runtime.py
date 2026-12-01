#!/usr/bin/env python3
"""Read-only inventory and direct-device synthetic tests; never uses AUTO/HETERO.

These tests establish runtime health, NOT AuK compatibility or performance.
Each device test runs in a subprocess with a timeout.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time


def inventory():
    commands = {
        "os": ["cat", "/etc/os-release"],
        "kernel": ["uname", "-a"],
        "cpu": ["lscpu"],
        "memory": ["cat", "/proc/meminfo"],
        "pci": ["lspci", "-nnk"],
        "packages": ["rpm", "-qa"],
        "opencl": ["clinfo", "-l"],
        "vulkan": ["vulkaninfo", "--summary"],
    }
    result = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for name, command in commands.items():
        try:
            p = subprocess.run(command, capture_output=True, text=True, timeout=30)
            result[name] = {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except (OSError, subprocess.TimeoutExpired) as e:
            result[name] = {"error": str(e)}
    result["python"] = sys.version
    result["python_packages"] = {}
    for name in ["openvino", "torch", "torchaudio", "transformers", "nncf", "onnx", "safetensors"]:
        try:
            result["python_packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["python_packages"][name] = None
    import openvino as ov
    core = ov.Core()
    result["openvino_version"] = ov.__version__
    result["devices"] = {}
    for device in core.available_devices:
        props = {}
        for key in ["FULL_DEVICE_NAME", "OPTIMIZATION_CAPABILITIES", "DEVICE_ARCHITECTURE",
                    "NPU_DRIVER_VERSION", "NPU_COMPILER_VERSION", "NPU_DEVICE_TOTAL_MEM_SIZE"]:
            try:
                props[key] = str(core.get_property(device, key))
            except RuntimeError:
                pass
        result["devices"][device] = props
    return result


def test_device(device, graph):
    import numpy as np
    import openvino as ov
    from openvino import opset13 as op
    core = ov.Core()
    rng = np.random.default_rng(42)
    if graph == "matmul":
        x = op.parameter([1, 64], np.float32, name="input")
        w = rng.normal(0, 0.05, [64, 64]).astype(np.float32)
        y = op.relu(op.matmul(x, op.constant(w), False, False))
        data = rng.normal(size=[1, 64]).astype(np.float32)
        reference = np.maximum(data @ w, 0)
    else:
        # Representative primitives only: 1D conv, Snake-like sin^2, transposed conv.
        x = op.parameter([1, 8, 250], np.float32, name="input")
        w = op.constant(rng.normal(0, 0.05, [8, 8, 3]).astype(np.float32))
        y = op.convolution(x, w, [1], [1], [1], [1])
        y = op.add(y, op.multiply(op.sin(y), op.sin(y)))
        y = op.convolution_backprop_data(y, w, [2], pads_begin=[1], pads_end=[1], dilations=[1])
        data = rng.normal(size=[1, 8, 250]).astype(np.float32)
        cpu = core.compile_model(ov.Model([y], [x]), "CPU")
        reference = cpu([data])[0].copy()
    model = ov.Model([y], [x])
    start = time.perf_counter()
    compiled = core.compile_model(model, device)
    compile_seconds = time.perf_counter() - start
    actual = compiled.get_property("EXECUTION_DEVICES")
    actual = [actual] if isinstance(actual, str) else list(actual)
    if not actual or any(d.split('.')[0] != device for d in actual):
        raise RuntimeError(f"Requested {device}, got {actual}")
    start = time.perf_counter()
    output = compiled([data])[0].copy()
    first_seconds = time.perf_counter() - start
    times = []
    for _ in range(10):
        start = time.perf_counter()
        compiled([data])
        times.append(time.perf_counter() - start)
    error = float(np.max(np.abs(output - reference)))
    passed = bool(np.allclose(output, reference, atol=0.02, rtol=0.02))
    print(json.dumps({"requested_device": device, "execution_devices": actual,
                      "graph": graph, "compile_seconds": compile_seconds,
                      "first_infer_seconds": first_seconds,
                      "median_warm_seconds": float(np.median(times)),
                      "max_abs_error_vs_cpu_or_numpy": error, "passed": passed}))
    if not passed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/runtime-probe.json")
    parser.add_argument("--device", choices=["CPU", "GPU", "NPU"])
    parser.add_argument("--graph", choices=["matmul", "audio_primitives"], default="matmul")
    args = parser.parse_args()
    if args.device:
        test_device(args.device, args.graph)
        return
    result = inventory()
    result["synthetic_tests"] = []
    for device in ["CPU", "GPU", "NPU"]:
        for graph in ["matmul", "audio_primitives"]:
            command = [sys.executable, __file__, "--device", device, "--graph", graph]
            try:
                p = subprocess.run(command, capture_output=True, text=True, timeout=60)
                record = {"device": device, "graph": graph, "exit_code": p.returncode,
                          "stdout": p.stdout, "stderr": p.stderr}
            except subprocess.TimeoutExpired:
                record = {"device": device, "graph": graph, "error": "60-second timeout"}
            result["synthetic_tests"].append(record)
            print(json.dumps(record), flush=True)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
