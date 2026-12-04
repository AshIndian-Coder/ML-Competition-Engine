from __future__ import annotations

from pathlib import Path

from ml_engine.core.enums import WorkerPlatform
from ml_engine.workers.runner import PackageExperimentRunner


class LocalWorkerAdapter:
    def __init__(self, worker_id: str = "LOCAL_001") -> None:
        self.worker_id = worker_id
        self._runner = PackageExperimentRunner()

    def run_package(
        self,
        outgoing_package_dir: Path,
        data_dir: Path,
        incoming_output_dir: Path,
    ) -> Path:
        return self._runner.execute_package(
            outgoing_package_dir=outgoing_package_dir,
            input_data_dir=data_dir,
            output_incoming_dir=incoming_output_dir,
            worker_id=self.worker_id,
            platform=WorkerPlatform.LOCAL,
        )
