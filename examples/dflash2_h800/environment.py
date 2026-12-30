"""Record the runtime used for a scan or benchmark without collecting model paths."""

import importlib.metadata as metadata
import json
import platform
import shutil
import subprocess

import torch


def runtime():
    versions = {}
    for package in (
        "sglang",
        "torch",
        "transformers",
        "triton",
        "flashinfer-python",
        "flashinfer-cubin",
        "flashinfer-jit-cache",
        "humming-kernels",
        "sgl-deep-gemm",
        "torch-memory-saver",
        "safetensors",
        "aiohttp",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None

    driver = None
    if smi := shutil.which("nvidia-smi"):
        result = subprocess.run(
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            driver = result.stdout.splitlines()[0].strip()
    devices = []
    for index in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(index)
        devices.append(
            dict(
                name=prop.name, sm=prop.major * 10 + prop.minor, bytes=prop.total_memory
            )
        )
    return dict(
        python=platform.python_version(),
        driver=driver,
        cuda=torch.version.cuda,
        visible_devices=devices,
        versions=versions,
    )


if __name__ == "__main__":
    print(json.dumps(runtime(), indent=2))
