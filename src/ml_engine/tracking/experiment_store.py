from __future__ import annotations

import json
from typing import Any

from ml_engine.core.contracts import (
    ExperimentManifest,
    generate_id,
    utc_now_iso,
)
from ml_engine.core.enums import ExperimentStatus, MetricDirection
from ml_engine.tracking.artifact_store import ArtifactStore


class ExperimentStore:
    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store

    def register_experiment(
        self,
        run_id: str,
        worker_id: str,
        model_family: str,
        model_version: str,
        dataset_hash: str,
        split_hash: str,
        code_version: str,
        resolved_config: dict[str, Any],
        selected_metric: str,
        experiment_id: str | None = None,
        status: ExperimentStatus = ExperimentStatus.PLANNED,
    ) -> ExperimentManifest:
        exp_id = experiment_id or generate_id("EXP")
        manifest = ExperimentManifest(
            experiment_id=exp_id,
            run_id=run_id,
            worker_id=worker_id,
            model_family=model_family,
            model_version=model_version,
            dataset_hash=dataset_hash,
            split_hash=split_hash,
            code_version=code_version,
            status=status,
            selected_metric=selected_metric,
            artifact_refs={"config": "config.json"},
        )
        self.artifact_store.create_experiment_dir(run_id, manifest, resolved_config)
        return manifest

    def mark_running(
        self, run_id: str, experiment_id: str, worker_id: str | None = None
    ) -> ExperimentManifest:
        manifest = self.artifact_store.load_experiment_manifest(run_id, experiment_id)
        manifest.status = ExperimentStatus.RUNNING
        manifest.started_at = utc_now_iso()
        if worker_id is not None:
            manifest.worker_id = worker_id
        self.artifact_store.update_experiment_manifest(run_id, manifest)
        return manifest

    def mark_exported(self, run_id: str, experiment_id: str, worker_id: str) -> ExperimentManifest:
        manifest = self.artifact_store.load_experiment_manifest(run_id, experiment_id)
        manifest.status = ExperimentStatus.EXPORTED
        manifest.worker_id = worker_id
        self.artifact_store.update_experiment_manifest(run_id, manifest)
        return manifest

    def mark_completed(
        self,
        run_id: str,
        experiment_id: str,
        selected_score: float,
        execution_seconds: float,
        artifact_refs: dict[str, str],
        status: ExperimentStatus = ExperimentStatus.COMPLETED,
    ) -> ExperimentManifest:
        manifest = self.artifact_store.load_experiment_manifest(run_id, experiment_id)
        manifest.status = status
        manifest.completed_at = utc_now_iso()
        manifest.execution_seconds = round(float(execution_seconds), 4)
        manifest.selected_score = float(selected_score)
        manifest.artifact_refs.update(artifact_refs)
        manifest.failure_reason = None
        self.artifact_store.update_experiment_manifest(run_id, manifest)
        return manifest

    def mark_failed(
        self,
        run_id: str,
        experiment_id: str,
        reason: str,
        execution_seconds: float = 0.0,
    ) -> ExperimentManifest:
        manifest = self.artifact_store.load_experiment_manifest(run_id, experiment_id)
        manifest.status = ExperimentStatus.FAILED
        manifest.completed_at = utc_now_iso()
        manifest.execution_seconds = round(float(execution_seconds), 4)
        manifest.failure_reason = reason
        self.artifact_store.update_experiment_manifest(run_id, manifest)
        self.artifact_store.event_log(run_id).emit(
            "experiment_failed",
            experiment_id,
            {"reason": reason},
        )
        return manifest

    def mark_paused(
        self,
        run_id: str,
        experiment_id: str,
        reason: str = "Interrupted by operator",
    ) -> ExperimentManifest:
        manifest = self.artifact_store.load_experiment_manifest(run_id, experiment_id)
        manifest.status = ExperimentStatus.PAUSED
        manifest.failure_reason = reason
        self.artifact_store.update_experiment_manifest(run_id, manifest)
        self.artifact_store.event_log(run_id).emit(
            "experiment_paused",
            experiment_id,
            {"reason": reason},
        )
        return manifest

    def get_experiment_config(self, run_id: str, experiment_id: str) -> dict[str, Any]:
        exp_dir = self.artifact_store.experiment_dir(run_id, experiment_id)
        return json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))

    def get_experiment_metrics(self, run_id: str, experiment_id: str) -> dict[str, Any]:
        exp_dir = self.artifact_store.experiment_dir(run_id, experiment_id)
        mfile = exp_dir / "metrics.json"
        if not mfile.exists():
            return {}
        return json.loads(mfile.read_text(encoding="utf-8"))

    def list_completed_experiments(
        self,
        run_id: str,
        direction: MetricDirection | None = None,
    ) -> list[ExperimentManifest]:
        completed = [
            exp
            for exp in self.artifact_store.list_experiments(run_id)
            if exp.status in {ExperimentStatus.COMPLETED, ExperimentStatus.IMPORTED}
            and exp.selected_score is not None
        ]
        if direction is None:
            return completed
        reverse = direction == MetricDirection.MAXIMIZE
        return sorted(completed, key=lambda item: float(item.selected_score or 0.0), reverse=reverse)
