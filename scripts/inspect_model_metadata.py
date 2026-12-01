#!/usr/bin/env python3
"""Fetch pinned configs, manifests and Safetensors headers, without full weights."""
import collections
import json
import math
from pathlib import Path
import struct
import urllib.request


SOURCES = {
    "audio-cpp/AuK-Base-and-Flash-GGUF": {
        "revision": "2814a16a49b822a5709e11a78cfd7c1662f19b61",
        "configs": ["config/auk-base.yaml", "config/auk-flash.yaml"],
        "weights": [],
    },
    "tencent/AuK-Flash": {
        "revision": "575b92f0895f75180bf2cbd35f2e176c5732b8ed",
        "configs": ["config.yaml"],
        "weights": ["auk_flash.safetensors", "vae.safetensors"],
    },
    "Qwen/Qwen2.5-Omni-3B": {
        "revision": "f75b40e3da2003cdd6e1829b1f420ca70797c34e",
        "configs": ["config.json", "preprocessor_config.json"],
        "weights": [f"model-0000{i}-of-00003.safetensors" for i in range(1, 4)],
    },
}


def read_exact(stream, size):
    result = bytearray()
    while len(result) < size:
        block = stream.read(size - len(result))
        if not block:
            raise EOFError(f"Expected {size} bytes, got {len(result)}")
        result.extend(block)
    return bytes(result)


def main():
    target = Path(__file__).resolve().parents[1] / "artifacts/model-metadata"
    target.mkdir(parents=True, exist_ok=True)
    summary = collections.defaultdict(lambda: {"elements": 0, "bytes": 0, "dtypes": []})
    for repo, spec in SOURCES.items():
        revision = spec["revision"]
        stem = repo.replace("/", "--")
        api = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
        with urllib.request.urlopen(api, timeout=45) as response:
            manifest = json.load(response)
        if manifest["sha"] != revision:
            raise ValueError(f"Revision mismatch for {repo}")
        (target / f"{stem}.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in spec["configs"]:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with urllib.request.urlopen(url, timeout=45) as response:
                content = response.read(1024 * 1024 + 1)
            if len(content) > 1024 * 1024:
                raise ValueError(f"Unexpectedly large config: {name}")
            (target / (stem + "--" + name.replace("/", "--"))).write_bytes(content)
        for name in spec["weights"]:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            request = urllib.request.Request(url, headers={"Range": "bytes=0-1048575"})
            with urllib.request.urlopen(request, timeout=45) as response:
                size = struct.unpack("<Q", read_exact(response, 8))[0]
                if size > 1048568:
                    raise ValueError(f"Header exceeds range limit: {size}")
                header = json.loads(read_exact(response, size))
            (target / f"{stem}--{name}.header.json").write_text(json.dumps(header, indent=2) + "\n")
            for key, tensor in header.items():
                if key == "__metadata__":
                    continue
                component = ("generator" if name.startswith("auk_") else
                             "vae" if name.startswith("vae") else ".".join(key.split(".")[:2]))
                totals = summary[repo + "/" + component]
                totals["elements"] += math.prod(tensor["shape"])
                totals["bytes"] += tensor["data_offsets"][1] - tensor["data_offsets"][0]
                if tensor["dtype"] not in totals["dtypes"]:
                    totals["dtypes"].append(tensor["dtype"])
            print(repo, name, "header bytes:", size, flush=True)
    (target / "parameter-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
