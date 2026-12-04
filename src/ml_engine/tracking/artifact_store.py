from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from ml_engine.core.contracts import (
    BlendConfig,
    ChampionManifest,
    DatasetManifest,
    EnsembleManifest,
    ExperimentManifest,
    ModelManifest,
    PromotionRecord,
    ReproductionManifest,
    RunManifest,
    RunStateTransition,
    SplitManifest,
    SubmissionManifest,
    SubmissionValidationReport,
    VerificationReport,
    WorkerExperimentRefs,
    WorkerImportReport,
    WorkerManifest,
    generate_id,
    sha256_file,
    utc_now_iso,
)
from ml_engine.core.enums import (
    ChampionSourceType,
    DataModality,
    MetricDirection,
    RunStatus,
    TaskType,
    ValidationStrategyType,
    WorkerPlatform,
)
from ml_engine.core.exceptions import (
    ArtifactError,
    ChecksumMismatchError,
    InvalidStateTransitionError,
)
from ml_engine.runtime.paths import ensure_within_directory
from ml_engine.tracking.event_log import EventLog
from ml_engine.tracking.provenance import ProvenanceTracker

ALLOWED_RUN_TRANSITIONS: dict[RunStatus, set[RunStatus]] = {
    RunStatus.INITIALIZED: {
        RunStatus.DATA_VALIDATED,
        RunStatus.SPLITS_READY,
        RunStatus.RUNNING,
        RunStatus.FAILED,
        RunStatus.ARCHIVED,
    },
    RunStatus.DATA_VALIDATED: {
        RunStatus.SPLITS_READY,
        RunStatus.RUNNING,
        RunStatus.FAILED,
        RunStatus.ARCHIVED,
    },
    RunStatus.SPLITS_READY: {
        RunStatus.RUNNING,
        RunStatus.EVALUATED,
        RunStatus.FAILED,
        RunStatus.ARCHIVED,
    },
    RunStatus.RUNNING: {
        RunStatus.RUNNING,
        RunStatus.EVALUATED,
        RunStatus.ENSEMBLED,
        RunStatus.COMPLETED,
        RunStatus.FAILED,
        RunStatus.ARCHIVED,
    },
    RunStatus.EVALUATED: {
        RunStatus.RUNNING,
        RunStatus.EVALUATED,
        RunStatus.ENSEMBLED,
        RunStatus.COMPLETED,
        RunStatus.FAILED,
        RunStatus.ARCHIVED,
    },
    RunStatus.ENSEMBLED: {
        RunStatus.RUNNING,
        RunStatus.EVALUATED,
        RunStatus.ENSEMBLED,
        RunStatus.COMPLETED,
        RunStatus.FAILED,
        RunStatus.ARCHIVED,
    },
    RunStatus.COMPLETED: {
        RunStatus.RUNNING,
        RunStatus.EVALUATED,
        RunStatus.ENSEMBLED,
        RunStatus.COMPLETED,
        RunStatus.ARCHIVED,
    },
    RunStatus.FAILED: {
        RunStatus.RUNNING,
        RunStatus.ARCHIVED,
    },
    RunStatus.ARCHIVED: set(),
}


def _validate_identifier(identifier: str) -> str:
    cleaned = identifier.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ArtifactError(f"Unsafe or empty artifact identifier: {identifier!r}")
    return cleaned


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, payload: Any) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    atomic_write_text(path, rendered)


def atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}.parquet"
    try:
        frame.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class ArtifactStore:
    def __init__(self, artifacts_root: Path) -> None:
        self.artifacts_root = artifacts_root.resolve()
        self.runs_root = self.artifacts_root / "runs"
        self.worker_packages_root = self.artifacts_root / "worker_packages"
        self.outgoing_root = self.worker_packages_root / "outgoing"
        self.incoming_root = self.worker_packages_root / "incoming"

    def ensure_base_dirs(self) -> None:
        for folder in (self.runs_root, self.outgoing_root, self.incoming_root):
            folder.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        safe_id = _validate_identifier(run_id)
        return ensure_within_directory(self.runs_root, self.runs_root / safe_id)

    def run_manifest_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "run_manifest.json"

    def dataset_manifest_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "data" / "dataset_manifest.json"

    def splits_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "splits"

    def split_manifest_path(self, run_id: str) -> Path:
        return self.splits_dir(run_id) / "split_manifest.json"

    def fold_assignments_path(self, run_id: str) -> Path:
        return self.splits_dir(run_id) / "fold_assignments.parquet"

    def custom_splits_dir(self, run_id: str) -> Path:
        return self.splits_dir(run_id) / "custom_splits"

    def experiments_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "experiments"

    def experiment_dir(self, run_id: str, experiment_id: str) -> Path:
        safe_exp = _validate_identifier(experiment_id)
        return ensure_within_directory(
            self.experiments_dir(run_id),
            self.experiments_dir(run_id) / safe_exp,
        )

    def workers_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "workers"

    def worker_dir(self, run_id: str, worker_id: str) -> Path:
        safe_worker = _validate_identifier(worker_id)
        return ensure_within_directory(
            self.workers_dir(run_id),
            self.workers_dir(run_id) / safe_worker,
        )

    def ensembles_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "ensembles"

    def ensemble_dir(self, run_id: str, ensemble_id: str) -> Path:
        safe_ens = _validate_identifier(ensemble_id)
        return ensure_within_directory(
            self.ensembles_dir(run_id),
            self.ensembles_dir(run_id) / safe_ens,
        )

    def champion_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "champion"

    def champion_manifest_path(self, run_id: str) -> Path:
        return self.champion_dir(run_id) / "champion_manifest.json"

    def promotion_history_path(self, run_id: str) -> Path:
        return self.champion_dir(run_id) / "promotion_history.jsonl"

    def submissions_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "submissions"

    def submission_dir(self, run_id: str, submission_id: str) -> Path:
        safe_sub = _validate_identifier(submission_id)
        return ensure_within_directory(
            self.submissions_dir(run_id),
            self.submissions_dir(run_id) / safe_sub,
        )

    def reproduction_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "reproduction"

    def bundle_dir(self, run_id: str, bundle_id: str) -> Path:
        safe_bundle = _validate_identifier(bundle_id)
        return ensure_within_directory(
            self.reproduction_dir(run_id),
            self.reproduction_dir(run_id) / safe_bundle,
        )

    def reports_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "reports"

    def logs_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "logs"

    def run_log_path(self, run_id: str) -> Path:
        return self.logs_dir(run_id) / "run.log"

    def event_log(self, run_id: str) -> EventLog:
        return EventLog(self.logs_dir(run_id) / "events.jsonl")

    def provenance(self, run_id: str) -> ProvenanceTracker:
        return ProvenanceTracker(self.logs_dir(run_id) / "provenance.jsonl")

    def list_runs(self) -> list[str]:
        if not self.runs_root.exists():
            return []
        return sorted(
            item.name
            for item in self.runs_root.iterdir()
            if item.is_dir() and (item / "run_manifest.json").exists()
        )

    def initialize_run(
        self,
        competition_id: str,
        config_hash: str,
        code_version: str,
        dependency_lock_hash: str,
        validation_strategy: ValidationStrategyType,
        selected_metric: str,
        metric_direction: MetricDirection,
        task_type: TaskType,
        modality: DataModality,
        runtime_metadata: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunManifest:
        self.ensure_base_dirs()
        resolved_run_id = _validate_identifier(run_id or generate_id("RUN"))
        rdir = self.run_dir(resolved_run_id)
        if rdir.exists():
            raise ArtifactError(f"Run directory already exists: {rdir}")
        for subdir in (
            rdir / "data",
            self.splits_dir(resolved_run_id),
            self.custom_splits_dir(resolved_run_id),
            self.experiments_dir(resolved_run_id),
            self.workers_dir(resolved_run_id),
            self.ensembles_dir(resolved_run_id),
            self.champion_dir(resolved_run_id),
            self.submissions_dir(resolved_run_id),
            self.reproduction_dir(resolved_run_id),
            self.reports_dir(resolved_run_id),
            self.logs_dir(resolved_run_id),
        ):
            subdir.mkdir(parents=True, exist_ok=True)
        (self.run_log_path(resolved_run_id)).touch()
        manifest = RunManifest(
            run_id=resolved_run_id,
            competition_id=competition_id,
            status=RunStatus.INITIALIZED,
            config_hash=config_hash,
            code_version=code_version,
            dependency_lock_hash=dependency_lock_hash,
            validation_strategy=validation_strategy,
            selected_metric=selected_metric,
            metric_direction=metric_direction,
            task_type=task_type,
            modality=modality,
            runtime_metadata=runtime_metadata or {},
            state_history=[
                RunStateTransition(
                    from_status=None,
                    to_status=RunStatus.INITIALIZED,
                    reason="Run initialized",
                )
            ],
        )
        atomic_write_json(self.run_manifest_path(resolved_run_id), manifest.model_dump(mode="json"))
        self.event_log(resolved_run_id).emit(
            "run_initialized", resolved_run_id, {"competition_id": competition_id}
        )
        return manifest

    def load_run_manifest(self, run_id: str) -> RunManifest:
        mpath = self.run_manifest_path(run_id)
        if not mpath.exists():
            raise ArtifactError(f"Run manifest not found for run {run_id}")
        return RunManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))

    def transition_run_status(self, run_id: str, new_status: RunStatus, reason: str = "") -> RunManifest:
        manifest = self.load_run_manifest(run_id)
        allowed = ALLOWED_RUN_TRANSITIONS.get(manifest.status, set())
        if new_status not in allowed:
            raise InvalidStateTransitionError(
                f"Invalid run transition {manifest.status} -> {new_status} for run {run_id}"
            )
        prev = manifest.status
        manifest.status = new_status
        manifest.updated_at = utc_now_iso()
        manifest.state_history.append(
            RunStateTransition(from_status=prev, to_status=new_status, reason=reason)
        )
        atomic_write_json(self.run_manifest_path(run_id), manifest.model_dump(mode="json"))
        self.event_log(run_id).emit(
            "run_status_changed",
            run_id,
            {"from": prev.value, "to": new_status.value, "reason": reason},
        )
        return manifest

    def save_dataset_manifest(self, run_id: str, dataset_manifest: DatasetManifest) -> Path:
        target = self.dataset_manifest_path(run_id)
        atomic_write_json(target, dataset_manifest.model_dump(mode="json"))
        run_manifest = self.load_run_manifest(run_id)
        run_manifest.dataset_manifest_ref = "data/dataset_manifest.json"
        run_manifest.dataset_hash = dataset_manifest.dataset_hash
        run_manifest.updated_at = utc_now_iso()
        atomic_write_json(self.run_manifest_path(run_id), run_manifest.model_dump(mode="json"))
        if run_manifest.status == RunStatus.INITIALIZED:
            self.transition_run_status(run_id, RunStatus.DATA_VALIDATED, "Dataset manifest registered")
        self.event_log(run_id).emit(
            "dataset_registered",
            dataset_manifest.dataset_id,
            {"dataset_hash": dataset_manifest.dataset_hash},
        )
        return target

    def load_dataset_manifest(self, run_id: str) -> DatasetManifest:
        path = self.dataset_manifest_path(run_id)
        if not path.exists():
            raise ArtifactError(f"Dataset manifest missing for run {run_id}")
        return DatasetManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def save_splits(
        self,
        run_id: str,
        split_manifest: SplitManifest,
        fold_assignments: pd.DataFrame,
        custom_payload: dict[str, Any] | None = None,
    ) -> Path:
        self.custom_splits_dir(run_id).mkdir(parents=True, exist_ok=True)
        if custom_payload is not None:
            custom_name = f"{split_manifest.split_id}.json"
            custom_path = self.custom_splits_dir(run_id) / custom_name
            atomic_write_json(custom_path, custom_payload)
            split_manifest.custom_split_ref = f"splits/custom_splits/{custom_name}"
        atomic_write_parquet(self.fold_assignments_path(run_id), fold_assignments)
        atomic_write_json(self.split_manifest_path(run_id), split_manifest.model_dump(mode="json"))
        run_manifest = self.load_run_manifest(run_id)
        run_manifest.split_manifest_ref = "splits/split_manifest.json"
        run_manifest.split_hash = split_manifest.split_hash
        run_manifest.updated_at = utc_now_iso()
        atomic_write_json(self.run_manifest_path(run_id), run_manifest.model_dump(mode="json"))
        if run_manifest.status in {RunStatus.INITIALIZED, RunStatus.DATA_VALIDATED}:
            self.transition_run_status(run_id, RunStatus.SPLITS_READY, "Validation splits persisted")
        self.event_log(run_id).emit(
            "splits_saved",
            split_manifest.split_id,
            {"split_hash": split_manifest.split_hash, "n_splits": split_manifest.n_splits},
        )
        return self.split_manifest_path(run_id)

    def load_split_manifest(self, run_id: str) -> SplitManifest:
        path = self.split_manifest_path(run_id)
        if not path.exists():
            raise ArtifactError(f"Split manifest missing for run {run_id}")
        return SplitManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def load_fold_assignments(self, run_id: str) -> pd.DataFrame:
        path = self.fold_assignments_path(run_id)
        if not path.exists():
            raise ArtifactError(f"Fold assignments missing for run {run_id}")
        return pd.read_parquet(path)

    def create_experiment_dir(
        self,
        run_id: str,
        manifest: ExperimentManifest,
        resolved_config: dict[str, Any],
    ) -> Path:
        exp_dir = self.experiment_dir(run_id, manifest.experiment_id)
        for subdir in (
            exp_dir / "model" / "model_artifacts",
            exp_dir / "preprocessing",
            exp_dir / "checkpoints",
            exp_dir / "logs",
        ):
            subdir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(exp_dir / "config.json", resolved_config)
        atomic_write_json(exp_dir / "experiment_manifest.json", manifest.model_dump(mode="json"))
        self.event_log(run_id).emit(
            "experiment_created",
            manifest.experiment_id,
            {"model_family": manifest.model_family, "worker_id": manifest.worker_id},
        )
        return exp_dir

    def update_experiment_manifest(self, run_id: str, manifest: ExperimentManifest) -> Path:
        exp_dir = self.experiment_dir(run_id, manifest.experiment_id)
        target = exp_dir / "experiment_manifest.json"
        atomic_write_json(target, manifest.model_dump(mode="json"))
        return target

    def load_experiment_manifest(self, run_id: str, experiment_id: str) -> ExperimentManifest:
        path = self.experiment_dir(run_id, experiment_id) / "experiment_manifest.json"
        if not path.exists():
            raise ArtifactError(f"Experiment manifest not found: {experiment_id}")
        return ExperimentManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def list_experiments(self, run_id: str) -> list[ExperimentManifest]:
        base = self.experiments_dir(run_id)
        if not base.exists():
            return []
        manifests: list[ExperimentManifest] = []
        for child in sorted(base.iterdir()):
            mfile = child / "experiment_manifest.json"
            if child.is_dir() and mfile.exists():
                manifests.append(
                    ExperimentManifest.model_validate(json.loads(mfile.read_text(encoding="utf-8")))
                )
        return manifests

    def save_experiment_outputs(
        self,
        run_id: str,
        experiment_id: str,
        metrics_payload: dict[str, Any],
        fold_metrics_df: pd.DataFrame,
        oof_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model_manifest: ModelManifest | None = None,
    ) -> dict[str, str]:
        exp_dir = self.experiment_dir(run_id, experiment_id)
        atomic_write_json(exp_dir / "metrics.json", metrics_payload)
        atomic_write_parquet(exp_dir / "fold_metrics.parquet", fold_metrics_df)
        atomic_write_parquet(exp_dir / "oof_predictions.parquet", oof_df)
        atomic_write_parquet(exp_dir / "test_predictions.parquet", test_df)
        refs = {
            "config": "config.json",
            "metrics": "metrics.json",
            "fold_metrics": "fold_metrics.parquet",
            "oof_predictions": "oof_predictions.parquet",
            "test_predictions": "test_predictions.parquet",
        }
        if model_manifest is not None:
            atomic_write_json(
                exp_dir / "model" / "model_manifest.json", model_manifest.model_dump(mode="json")
            )
            refs["model_manifest"] = "model/model_manifest.json"
        return refs

    def verify_model_artifacts(self, run_id: str, experiment_id: str) -> ModelManifest:
        exp_dir = self.experiment_dir(run_id, experiment_id)
        mpath = exp_dir / "model" / "model_manifest.json"
        if not mpath.exists():
            raise ArtifactError(f"Model manifest missing for experiment {experiment_id}")
        manifest = ModelManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
        artifacts_dir = exp_dir / "model" / "model_artifacts"
        for item in manifest.files:
            fpath = ensure_within_directory(artifacts_dir, artifacts_dir / item.filename)
            if not fpath.exists():
                raise ArtifactError(f"Expected model artifact missing: {fpath}")
            actual_hash = sha256_file(fpath)
            if actual_hash != item.sha256:
                raise ChecksumMismatchError(
                    f"Model artifact checksum mismatch for {item.filename}: {actual_hash} != {item.sha256}"
                )
        return manifest

    def register_worker(
        self,
        run_id: str,
        worker_id: str,
        platform: WorkerPlatform,
        environment: dict[str, Any] | None = None,
        assigned_experiment_ids: list[str] | None = None,
    ) -> WorkerManifest:
        wdir = self.worker_dir(run_id, worker_id)
        wdir.mkdir(parents=True, exist_ok=True)
        mpath = wdir / "worker_manifest.json"
        refs_path = wdir / "experiment_refs.json"
        if mpath.exists():
            existing = WorkerManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
            for exp_id in assigned_experiment_ids or []:
                if exp_id not in existing.assigned_experiment_ids:
                    existing.assigned_experiment_ids.append(exp_id)
            if environment:
                existing.environment = environment
            existing.updated_at = utc_now_iso()
            manifest = existing
        else:
            manifest = WorkerManifest(
                worker_id=worker_id,
                run_id=run_id,
                platform=platform,
                environment=environment or {},
                assigned_experiment_ids=list(assigned_experiment_ids or []),
            )
        atomic_write_json(mpath, manifest.model_dump(mode="json"))
        if not refs_path.exists():
            refs = WorkerExperimentRefs(
                worker_id=worker_id,
                run_id=run_id,
                experiment_ids=list(manifest.assigned_experiment_ids),
            )
            atomic_write_json(refs_path, refs.model_dump(mode="json"))
        return manifest

    def record_worker_import(
        self,
        run_id: str,
        worker_id: str,
        platform: WorkerPlatform,
        environment: dict[str, Any],
        report: WorkerImportReport,
        artifact_refs: dict[str, str] | None = None,
    ) -> None:
        manifest = self.register_worker(run_id, worker_id, platform, environment=environment)
        for exp_id in report.accepted_experiment_ids:
            if exp_id not in manifest.completed_experiment_ids:
                manifest.completed_experiment_ids.append(exp_id)
            if exp_id not in manifest.assigned_experiment_ids:
                manifest.assigned_experiment_ids.append(exp_id)
        manifest.updated_at = utc_now_iso()
        wdir = self.worker_dir(run_id, worker_id)
        atomic_write_json(wdir / "worker_manifest.json", manifest.model_dump(mode="json"))
        refs_path = wdir / "experiment_refs.json"
        if refs_path.exists():
            refs = WorkerExperimentRefs.model_validate(json.loads(refs_path.read_text(encoding="utf-8")))
        else:
            refs = WorkerExperimentRefs(worker_id=worker_id, run_id=run_id)
        if report.package_id not in refs.package_ids:
            refs.package_ids.append(report.package_id)
        for exp_id in report.accepted_experiment_ids:
            if exp_id not in refs.experiment_ids:
                refs.experiment_ids.append(exp_id)
        if artifact_refs:
            refs.artifact_refs.update(artifact_refs)
        atomic_write_json(refs_path, refs.model_dump(mode="json"))
        atomic_write_json(wdir / "import_report.json", report.model_dump(mode="json"))
        history_path = wdir / "import_history.jsonl"
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(report.model_dump(mode="json"), sort_keys=True) + "\n")

    def save_ensemble(
        self,
        run_id: str,
        manifest: EnsembleManifest,
        blend_config: BlendConfig,
        metrics_payload: dict[str, Any],
        oof_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Path:
        edir = self.ensemble_dir(run_id, manifest.ensemble_id)
        (edir / "meta_model").mkdir(parents=True, exist_ok=True)
        atomic_write_json(edir / "ensemble_manifest.json", manifest.model_dump(mode="json"))
        atomic_write_json(edir / "blend_config.json", blend_config.model_dump(mode="json"))
        atomic_write_json(edir / "ensemble_metrics.json", metrics_payload)
        atomic_write_parquet(edir / "oof_predictions.parquet", oof_df)
        atomic_write_parquet(edir / "test_predictions.parquet", test_df)
        self.event_log(run_id).emit(
            "ensemble_saved",
            manifest.ensemble_id,
            {"method": manifest.method.value, "score": manifest.selected_score},
        )
        return edir

    def list_ensembles(self, run_id: str) -> list[EnsembleManifest]:
        base = self.ensembles_dir(run_id)
        if not base.exists():
            return []
        items: list[EnsembleManifest] = []
        for child in sorted(base.iterdir()):
            mpath = child / "ensemble_manifest.json"
            if child.is_dir() and mpath.exists():
                items.append(EnsembleManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8"))))
        return items

    def load_ensemble_manifest(self, run_id: str, ensemble_id: str) -> EnsembleManifest:
        mpath = self.ensemble_dir(run_id, ensemble_id) / "ensemble_manifest.json"
        if not mpath.exists():
            raise ArtifactError(f"Ensemble manifest not found: {ensemble_id}")
        return EnsembleManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))

    def promote_champion(
        self,
        run_id: str,
        source_type: ChampionSourceType,
        source_id: str,
        selected_metric: str,
        metric_direction: MetricDirection,
        selected_score: float,
        validation_metrics: dict[str, float],
        artifact_refs: dict[str, str],
        rationale: str,
        action: str = "promote",
    ) -> ChampionManifest:
        cpath = self.champion_manifest_path(run_id)
        prev_id: str | None = None
        prev_type: ChampionSourceType | None = None
        if cpath.exists():
            prev = ChampionManifest.model_validate(json.loads(cpath.read_text(encoding="utf-8")))
            prev_id = prev.source_id
            prev_type = prev.source_type
        champion = ChampionManifest(
            run_id=run_id,
            source_type=source_type,
            source_id=source_id,
            selected_metric=selected_metric,
            metric_direction=metric_direction,
            selected_score=selected_score,
            validation_metrics=validation_metrics,
            artifact_refs=artifact_refs,
            rationale=rationale,
            previous_source_id=prev_id,
            previous_source_type=prev_type,
        )
        atomic_write_json(cpath, champion.model_dump(mode="json"))
        record = PromotionRecord(
            action=action,
            run_id=run_id,
            source_type=source_type,
            source_id=source_id,
            selected_metric=selected_metric,
            selected_score=selected_score,
            previous_source_id=prev_id,
            rationale=rationale,
        )
        hpath = self.promotion_history_path(run_id)
        hpath.parent.mkdir(parents=True, exist_ok=True)
        with hpath.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")
        self.event_log(run_id).emit(
            "champion_updated",
            source_id,
            {"action": action, "source_type": source_type.value, "score": selected_score},
        )
        return champion

    def load_champion(self, run_id: str) -> ChampionManifest:
        cpath = self.champion_manifest_path(run_id)
        if not cpath.exists():
            raise ArtifactError(f"No champion registered for run {run_id}")
        return ChampionManifest.model_validate(json.loads(cpath.read_text(encoding="utf-8")))

    def read_promotion_history(self, run_id: str) -> list[PromotionRecord]:
        hpath = self.promotion_history_path(run_id)
        if not hpath.exists():
            return []
        records: list[PromotionRecord] = []
        for line in hpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(PromotionRecord.model_validate(json.loads(line)))
        return records

    def rollback_champion(self, run_id: str, rationale: str = "Manual champion rollback") -> ChampionManifest:
        current = self.load_champion(run_id)
        if not current.previous_source_id or not current.previous_source_type:
            raise ArtifactError(f"No previous champion available for rollback in run {run_id}")
        prev_id = current.previous_source_id
        prev_type = current.previous_source_type
        if prev_type == ChampionSourceType.EXPERIMENT:
            exp_dir = self.experiment_dir(run_id, prev_id)
            metrics_data = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
            score = float(metrics_data["selected_score"])
            val_metrics = {k: float(v) for k, v in metrics_data.get("overall_metrics", {}).items()}
            refs = {
                "oof_predictions": f"experiments/{prev_id}/oof_predictions.parquet",
                "test_predictions": f"experiments/{prev_id}/test_predictions.parquet",
                "config": f"experiments/{prev_id}/config.json",
            }
        else:
            ens_dir = self.ensemble_dir(run_id, prev_id)
            metrics_data = json.loads((ens_dir / "ensemble_metrics.json").read_text(encoding="utf-8"))
            score = float(metrics_data["selected_score"])
            val_metrics = {k: float(v) for k, v in metrics_data.get("overall_metrics", {}).items()}
            refs = {
                "oof_predictions": f"ensembles/{prev_id}/oof_predictions.parquet",
                "test_predictions": f"ensembles/{prev_id}/test_predictions.parquet",
                "config": f"ensembles/{prev_id}/blend_config.json",
            }
        return self.promote_champion(
            run_id=run_id,
            source_type=prev_type,
            source_id=prev_id,
            selected_metric=current.selected_metric,
            metric_direction=current.metric_direction,
            selected_score=score,
            validation_metrics=val_metrics,
            artifact_refs=refs,
            rationale=rationale,
            action="rollback",
        )

    def save_submission_record(
        self,
        run_id: str,
        submission_id: str,
        submission_df: pd.DataFrame,
        manifest: SubmissionManifest,
        validation_report: SubmissionValidationReport,
    ) -> Path:
        sdir = self.submission_dir(run_id, submission_id)
        if sdir.exists():
            raise ArtifactError(f"Submission {submission_id} already exists and is immutable")
        sdir.mkdir(parents=True, exist_ok=False)
        csv_path = sdir / "submission.csv"
        csv_bytes = submission_df.to_csv(index=False).encode("utf-8")
        atomic_write_bytes(csv_path, csv_bytes)
        manifest.file_sha256 = sha256_file(csv_path)
        atomic_write_json(sdir / "submission_manifest.json", manifest.model_dump(mode="json"))
        atomic_write_json(sdir / "validation_report.json", validation_report.model_dump(mode="json"))
        self.event_log(run_id).emit(
            "submission_recorded",
            submission_id,
            {"is_valid": validation_report.is_valid, "sha256": manifest.file_sha256},
        )
        return sdir

    def save_reproduction_record(
        self,
        run_id: str,
        bundle_id: str,
        manifest: ReproductionManifest,
        bundle_bytes: bytes,
        verification_report: VerificationReport | None = None,
    ) -> Path:
        bdir = self.bundle_dir(run_id, bundle_id)
        bdir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(bdir / "reproduction_bundle.zip", bundle_bytes)
        atomic_write_json(bdir / "reproduction_manifest.json", manifest.model_dump(mode="json"))
        if verification_report is not None:
            atomic_write_json(bdir / "verification_report.json", verification_report.model_dump(mode="json"))
        self.event_log(run_id).emit(
            "reproduction_bundle_created", bundle_id, {"source_id": manifest.source_id}
        )
        return bdir

    def save_verification_report(
        self,
        run_id: str,
        bundle_id: str,
        report: VerificationReport,
    ) -> Path:
        bdir = self.bundle_dir(run_id, bundle_id)
        target = bdir / "verification_report.json"
        atomic_write_json(target, report.model_dump(mode="json"))
        self.event_log(run_id).emit(
            "reproduction_verified",
            bundle_id,
            {"verified": report.verified, "max_test_abs_diff": report.max_test_abs_diff},
        )
        return target
