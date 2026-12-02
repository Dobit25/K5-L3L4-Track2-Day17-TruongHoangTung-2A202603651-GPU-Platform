"""Bonus: Local GPU verification ladder (Driver -> Runtime -> Visibility -> Compute)."""
from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "bonus" / "local_gpu_ladder.json"


def run_ladder() -> dict:
    # Level 1: Hardware & NVIDIA Driver
    smi_exe = shutil.which("nvidia-smi")
    smi_query = None
    if smi_exe:
        res = subprocess.run(
            [
                smi_exe,
                "--query-gpu=name,driver_version,memory.total,compute_cap,vbios_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        smi_query = res.stdout.strip() if res.returncode == 0 else res.stderr.strip()

    # Level 2 & 3: Python, PyTorch, CUDA Runtime, cuDNN, Device Visibility
    import torch
    import torchvision

    cuda_avail = torch.cuda.is_available()
    info = {
        "timestamp": time.time(),
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "python_exe": os.path.basename(sys.executable),
        "level1_nvidia_smi": smi_query,
        "level2_runtime": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "level3_visibility": {
            "cuda_available": cuda_avail,
            "device_count": torch.cuda.device_count() if cuda_avail else 0,
            "device_name": torch.cuda.get_device_name(0) if cuda_avail else None,
            "compute_capability": list(torch.cuda.get_device_capability(0)) if cuda_avail else None,
        },
    }

    # Level 4: Warmed-up Compute Smoke Test (1024x1024 matmul fp32 vs fp16)
    if cuda_avail:
        compute = {}
        for label, dtype in [("fp32", torch.float32), ("fp16", torch.float16)]:
            a = torch.randn(1024, 1024, device="cuda", dtype=dtype)
            b = torch.randn(1024, 1024, device="cuda", dtype=dtype)
            for _ in range(5):
                _ = a @ b
            torch.cuda.synchronize()
            times_ms = []
            for _ in range(20):
                t0 = time.perf_counter()
                c = a @ b
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            compute[label] = {
                "median_ms": round(statistics.median(times_ms), 4),
                "min_ms": round(min(times_ms), 4),
                "checksum": round(float(c.float().norm().item()), 3),
            }
        info["level4_compute_matmul_1024"] = compute

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    run_ladder()

