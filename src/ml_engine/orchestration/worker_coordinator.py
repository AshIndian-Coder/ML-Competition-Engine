from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import ExperimentManifest, WorkerImportReport
from ml_engine.core.enums import WorkerPlatform
from ml_engine.tracking.artifact_store import ArtifactStore
from ml_engine.training.trainer import ExperimentTrainer
from ml_engine.workers.exporter import export_outgoing_package
from ml_engine.workers.importer import import_worker_package


class WorkerCoordinator:
    def __init__(
        self,
        artifact_store: ArtifactStore,
        trainer: ExperimentTrainer,
        kaggle_requirements_path: Path | None = None,
    ) -> None:
        self.artifact_store = artifact_store
        self.trainer = trainer
        self.kaggle_requirements_path = kaggle_requirements_path

    def assign_and_export(
        self,
        run_id: str,
        model_family: str,
        worker_id: str,
        platform: WorkerPlatform = WorkerPlatform.KAGGLE,
        model_params: dict[str, Any] | None = None,
        experiment_id: str | None = None,
        package_id: str | None = None,
    ) -> tuple[ExperimentManifest, str, Path]:
        planned = self.trainer.plan_experiment(
            run_id=run_id,
            model_family=model_family,
            model_params=model_params,
            worker_id=worker_id,
            experiment_id=experiment_id,
        )
        pkg_id, pkg_dir = export_outgoing_package(
            artifact_store=self.artifact_store,
            run_id=run_id,
            experiment_id=planned.experiment_id,
            destination_worker_id=worker_id,
            destination_platform=platform,
            kaggle_requirements_path=self.kaggle_requirements_path,
            package_id=package_id,
        )
        return planned, pkg_id, pkg_dir

    def collect_worker_result(
        self,
        run_id: str,
        package_source: Path,
        competition_config: CompetitionConfig,
        expected_test_ids: list[str],
        strict: bool = True,
    ) -> WorkerImportReport:
        return import_worker_package(
            artifact_store=self.artifact_store,
            run_id=run_id,
            package_source=package_source,
            competition_config=competition_config,
            expected_test_ids=expected_test_ids,
            strict=strict,
        )
