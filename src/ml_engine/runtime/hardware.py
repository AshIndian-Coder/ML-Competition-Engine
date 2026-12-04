from __future__ import annotations

import importlib.util
import platform
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

import psutil


@dataclass(frozen=True)
class GPUDeviceInfo:
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float


@dataclass(frozen=True)
class HardwareSummary:
    cpu_architecture: str
    logical_cpus: int
    physical_cpus: int
    total_ram_gb: float
    available_ram_gb: float
    gpu_available: bool
    cuda_version: str | None
    gpus: list[GPUDeviceInfo]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_torch_gpus() -> tuple[bool, str | None, list[GPUDeviceInfo]]:
    if importlib.util.find_spec("torch") is None:
        return False, None, []
    try:
        import torch

        if not torch.cuda.is_available():
            return False, None, []
        devices: list[GPUDeviceInfo] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            total_gb = round(float(props.total_memory) / (1024**3), 3)
            free_gb = total_gb
            try:
                free_bytes, _ = torch.cuda.mem_get_info(idx)
                free_gb = round(float(free_bytes) / (1024**3), 3)
            except Exception:
                free_gb = total_gb
            devices.append(
                GPUDeviceInfo(
                    index=idx,
                    name=str(props.name),
                    total_vram_gb=total_gb,
                    free_vram_gb=free_gb,
                )
            )
        return True, getattr(torch.version, "cuda", None), devices
    except Exception:
        return False, None, []


def _probe_nvidia_smi() -> tuple[bool, str | None, list[GPUDeviceInfo]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, None, []
        devices: list[GPUDeviceInfo] = []
        for line in proc.stdout.strip().splitlines():
            parts = [item.strip() for item in line.split(",")]
            if len(parts) < 4:
                continue
            devices.append(
                GPUDeviceInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_vram_gb=round(float(parts[2]) / 1024.0, 3),
                    free_vram_gb=round(float(parts[3]) / 1024.0, 3),
                )
            )
        return bool(devices), None, devices
    except Exception:
        return False, None, []


def detect_hardware() -> HardwareSummary:
    vm = psutil.virtual_memory()
    logical_cpus = psutil.cpu_count(logical=True) or 1
    physical_cpus = psutil.cpu_count(logical=False) or logical_cpus
    gpu_ok, cuda_ver, gpus = _probe_torch_gpus()
    if not gpu_ok:
        gpu_ok, cuda_ver, gpus = _probe_nvidia_smi()
    return HardwareSummary(
        cpu_architecture=platform.machine() or "unknown",
        logical_cpus=logical_cpus,
        physical_cpus=physical_cpus,
        total_ram_gb=round(float(vm.total) / (1024**3), 3),
        available_ram_gb=round(float(vm.available) / (1024**3), 3),
        gpu_available=gpu_ok,
        cuda_version=cuda_ver,
        gpus=gpus,
    )
