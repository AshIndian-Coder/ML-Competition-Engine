from __future__ import annotations

from pathlib import Path

import pytest

from ml_engine.core.config import RuntimeConfig
from ml_engine.runtime.hardware import GPUDeviceInfo, HardwareSummary, detect_hardware
from ml_engine.runtime.resource_policy import ResourcePolicy

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.smoke
def test_kaggle_requirements_and_hardware_resource_policy_smoke() -> None:
    req_path = REPO_ROOT / "requirements" / "kaggle.txt"
    assert req_path.exists()
    content = req_path.read_text(encoding="utf-8")
    assert "pydantic" in content
    assert "nvidia-cuda" not in content

    detected = detect_hardware()
    assert detected.logical_cpus >= 1
    assert detected.total_ram_gb > 0.0

    simulated_victus = HardwareSummary(
        cpu_architecture="AMD64",
        logical_cpus=16,
        physical_cpus=8,
        total_ram_gb=24.0,
        available_ram_gb=18.0,
        gpu_available=True,
        cuda_version="12.4",
        gpus=[
            GPUDeviceInfo(
                index=0, name="NVIDIA GeForce RTX 5050 Laptop GPU", total_vram_gb=8.0, free_vram_gb=7.5
            )
        ],
    )
    local_policy = ResourcePolicy(
        RuntimeConfig(device_preference="auto", max_vram_gb=8.0, default_batch_size=128),
        hardware=simulated_victus,
    )
    budget = local_policy.resolve()
    assert budget.device == "cuda"
    assert budget.batch_size <= 64
    assert local_policy.reduce_batch_size_on_oom(budget.batch_size) == budget.batch_size // 2

    cpu_only = HardwareSummary(
        cpu_architecture="x86_64",
        logical_cpus=4,
        physical_cpus=2,
        total_ram_gb=16.0,
        available_ram_gb=12.0,
        gpu_available=False,
        cuda_version=None,
        gpus=[],
    )
    fallback_policy = ResourcePolicy(
        RuntimeConfig(device_preference="cuda", cpu_fallback=True),
        hardware=cpu_only,
    )
    assert fallback_policy.select_device() == "cpu"
