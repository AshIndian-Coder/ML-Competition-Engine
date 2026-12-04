from __future__ import annotations

import json
from pathlib import Path

from ml_engine.core.contracts import InputSpec
from ml_engine.core.enums import WorkerPlatform
from ml_engine.core.exceptions import WorkerPackageError
from ml_engine.workers.runner import PackageExperimentRunner


class KaggleWorkerAdapter:
    def __init__(
        self,
        worker_id: str = "KAGGLE_001",
        kaggle_input_root: Path | None = None,
        kaggle_working_root: Path | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.kaggle_input_root = (kaggle_input_root or Path("/kaggle/input")).resolve()
        self.kaggle_working_root = (kaggle_working_root or Path("/kaggle/working")).resolve()
        self._runner = PackageExperimentRunner()

    def resolve_dataset_dir(self, outgoing_package_dir: Path, explicit_data_dir: Path | None = None) -> Path:
        if explicit_data_dir is not None and explicit_data_dir.exists():
            return explicit_data_dir.resolve()
        spec = InputSpec.model_validate(
            json.loads((outgoing_package_dir / "input_spec.json").read_text(encoding="utf-8"))
        )
        if spec.kaggle_dataset_slug:
            slug_dir = self.kaggle_input_root / spec.kaggle_dataset_slug
            if slug_dir.exists():
                return slug_dir
        comp_dir = self.kaggle_input_root / spec.competition_id
        if comp_dir.exists():
            return comp_dir
        if self.kaggle_input_root.exists():
            return self.kaggle_input_root
        raise WorkerPackageError(f"Unable to locate Kaggle input dataset under {self.kaggle_input_root}")

    def run_package(
        self,
        outgoing_package_dir: Path,
        explicit_data_dir: Path | None = None,
        output_package_dir: Path | None = None,
    ) -> Path:
        data_dir = self.resolve_dataset_dir(outgoing_package_dir, explicit_data_dir)
        pkg_id = outgoing_package_dir.name
        dest = output_package_dir or (self.kaggle_working_root / "incoming" / pkg_id)
        return self._runner.execute_package(
            outgoing_package_dir=outgoing_package_dir,
            input_data_dir=data_dir,
            output_incoming_dir=dest,
            worker_id=self.worker_id,
            platform=WorkerPlatform.KAGGLE,
        )
