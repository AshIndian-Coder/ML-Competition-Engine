from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ml_engine.core.exceptions import SecurityViolationError


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise SecurityViolationError(f"Path {target_path} escapes allowed base directory {base_dir}") from exc
    return resolved_target


@dataclass(frozen=True)
class ProjectPaths:
    root_dir: Path
    data_dir: Path
    artifacts_dir: Path
    outputs_dir: Path

    @classmethod
    def from_root(
        cls,
        root_dir: Path | None = None,
        data_rel: str = "data",
        artifacts_rel: str = "artifacts",
        outputs_rel: str = "outputs",
    ) -> ProjectPaths:
        resolved_root = (root_dir or Path(os.environ.get("ML_ENGINE_ROOT_DIR", "."))).resolve()
        data_path = Path(data_rel) if Path(data_rel).is_absolute() else resolved_root / data_rel
        artifacts_path = (
            Path(artifacts_rel) if Path(artifacts_rel).is_absolute() else resolved_root / artifacts_rel
        )
        outputs_path = Path(outputs_rel) if Path(outputs_rel).is_absolute() else resolved_root / outputs_rel
        return cls(
            root_dir=resolved_root,
            data_dir=data_path.resolve(),
            artifacts_dir=artifacts_path.resolve(),
            outputs_dir=outputs_path.resolve(),
        )

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_data_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def cache_data_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def runs_dir(self) -> Path:
        return self.artifacts_dir / "runs"

    @property
    def worker_packages_dir(self) -> Path:
        return self.artifacts_dir / "worker_packages"

    @property
    def outgoing_packages_dir(self) -> Path:
        return self.worker_packages_dir / "outgoing"

    @property
    def incoming_packages_dir(self) -> Path:
        return self.worker_packages_dir / "incoming"

    @property
    def output_reports_dir(self) -> Path:
        return self.outputs_dir / "reports"

    @property
    def output_submissions_dir(self) -> Path:
        return self.outputs_dir / "submissions"

    @property
    def configs_dir(self) -> Path:
        return self.root_dir / "configs"

    def ensure_runtime_directories(self) -> None:
        for directory in (
            self.raw_data_dir,
            self.interim_data_dir,
            self.processed_data_dir,
            self.cache_data_dir,
            self.runs_dir,
            self.outgoing_packages_dir,
            self.incoming_packages_dir,
            self.output_reports_dir,
            self.output_submissions_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def resolve_data_path(self, raw_path: str | Path) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate.resolve()
        root_candidate = (self.root_dir / candidate).resolve()
        if root_candidate.exists():
            return root_candidate
        return (self.data_dir / candidate).resolve()
