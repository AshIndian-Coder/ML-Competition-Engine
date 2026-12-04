from __future__ import annotations

from dataclasses import dataclass

from ml_engine.core.config import RuntimeConfig
from ml_engine.core.exceptions import ResourceExhaustedError
from ml_engine.runtime.hardware import HardwareSummary, detect_hardware


@dataclass(frozen=True)
class ResolvedComputeBudget:
    device: str
    cpu_threads: int
    batch_size: int
    ram_limit_gb: float
    vram_limit_gb: float


class ResourcePolicy:
    def __init__(self, runtime_config: RuntimeConfig, hardware: HardwareSummary | None = None) -> None:
        self.runtime_config = runtime_config
        self.hardware = hardware or detect_hardware()

    def select_device(self) -> str:
        pref = self.runtime_config.device_preference.lower()
        if pref == "cpu":
            return "cpu"
        if pref in {"cuda", "gpu"}:
            if self.hardware.gpu_available:
                return "cuda"
            if self.runtime_config.cpu_fallback:
                return "cpu"
            raise ResourceExhaustedError("CUDA requested without GPU and cpu_fallback=False")
        return "cuda" if self.hardware.gpu_available else "cpu"

    def select_cpu_threads(self) -> int:
        return max(1, min(self.runtime_config.max_cpu_workers, self.hardware.logical_cpus))

    def select_batch_size(self, requested_batch_size: int | None = None) -> int:
        base = requested_batch_size or self.runtime_config.default_batch_size
        device = self.select_device()
        if device == "cuda" and self.hardware.gpus:
            free_vram = min(
                self.hardware.gpus[0].free_vram_gb,
                self.runtime_config.max_vram_gb if self.runtime_config.max_vram_gb > 0 else 999.0,
            )
            if free_vram < 2.0:
                base = min(base, 16)
            elif free_vram < 4.5:
                base = min(base, 32)
            elif free_vram <= 8.5:
                base = min(base, 64)
        elif self.hardware.available_ram_gb < 4.0:
            base = min(base, 32)
        return max(self.runtime_config.min_batch_size, base)

    def reduce_batch_size_on_oom(self, current_batch_size: int) -> int:
        next_batch = current_batch_size // 2
        if next_batch < self.runtime_config.min_batch_size:
            raise ResourceExhaustedError(
                f"Cannot reduce batch size below minimum ({self.runtime_config.min_batch_size}) after memory error"
            )
        return next_batch

    def resolve(self, requested_batch_size: int | None = None) -> ResolvedComputeBudget:
        return ResolvedComputeBudget(
            device=self.select_device(),
            cpu_threads=self.select_cpu_threads(),
            batch_size=self.select_batch_size(requested_batch_size),
            ram_limit_gb=min(self.runtime_config.max_ram_gb, self.hardware.total_ram_gb),
            vram_limit_gb=self.runtime_config.max_vram_gb,
        )
