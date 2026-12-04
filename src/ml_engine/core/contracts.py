from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ml_engine.core.enums import (
    ChampionSourceType,
    DataModality,
    EnsembleStrategy,
    ExperimentStatus,
    MetricDirection,
    PackageDirection,
    RunStatus,
    TaskType,
    ValidationStrategyType,
    WorkerPlatform,
)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def generate_id(prefix: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    token = uuid.uuid4().hex[:10].upper()
    return f"{prefix}_{stamp}_{token}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_hash(payload: Any) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256_bytes(serialized)


class StrictContract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetFileEntry(StrictContract):
    file_id: str
    role: str
    relative_path: str
    source_uri: str
    file_format: str
    sha256: str
    size_bytes: int
    shape: list[int]


class FeatureColumnSpec(StrictContract):
    name: str
    dtype: str
    semantic_type: str
    nullable: bool
    missing_fraction: float = 0.0
    cardinality: int = 0


class TargetSpec(StrictContract):
    columns: list[str]
    task_type: TaskType
    classes: list[str] = Field(default_factory=list)
    dtype: str = "float64"
    verified: bool = True


class DatasetManifest(StrictContract):
    dataset_id: str
    competition_id: str
    dataset_version: str
    modality: DataModality
    id_column: str
    group_column: str | None = None
    time_column: str | None = None
    files: list[DatasetFileEntry]
    feature_schema: list[FeatureColumnSpec]
    target_info: TargetSpec | None = None
    source_info: dict[str, Any] = Field(default_factory=dict)
    dataset_hash: str
    created_at: str = Field(default_factory=utc_now_iso)


class SplitManifest(StrictContract):
    split_id: str
    run_id: str
    strategy: ValidationStrategyType
    n_splits: int
    seed: int
    shuffle: bool = True
    group_column: str | None = None
    time_column: str | None = None
    purge_gap: int = 0
    dataset_hash: str
    split_hash: str
    sample_count: int
    fold_sizes: dict[str, int]
    custom_split_ref: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    details: dict[str, Any] = Field(default_factory=dict)


class RunStateTransition(StrictContract):
    from_status: RunStatus | None
    to_status: RunStatus
    timestamp: str = Field(default_factory=utc_now_iso)
    reason: str = ""


class RunManifest(StrictContract):
    run_id: str
    competition_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    status: RunStatus = RunStatus.INITIALIZED
    config_hash: str
    dataset_manifest_ref: str | None = None
    dataset_hash: str | None = None
    split_manifest_ref: str | None = None
    split_hash: str | None = None
    code_version: str
    dependency_lock_hash: str
    validation_strategy: ValidationStrategyType
    selected_metric: str
    metric_direction: MetricDirection
    task_type: TaskType
    modality: DataModality
    runtime_metadata: dict[str, Any] = Field(default_factory=dict)
    state_history: list[RunStateTransition] = Field(default_factory=list)


class ModelArtifactFile(StrictContract):
    filename: str
    sha256: str
    size_bytes: int


class ModelManifest(StrictContract):
    experiment_id: str
    model_family: str
    model_version: str
    format: str
    serializer: str
    library_name: str
    library_version: str
    files: list[ModelArtifactFile]
    feature_names: list[str] = Field(default_factory=list)
    class_ordering: list[str] = Field(default_factory=list)
    inference_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class ExperimentManifest(StrictContract):
    experiment_id: str
    run_id: str
    worker_id: str
    model_family: str
    model_version: str
    dataset_hash: str
    split_hash: str
    code_version: str
    created_at: str = Field(default_factory=utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None
    execution_seconds: float = 0.0
    status: ExperimentStatus = ExperimentStatus.PLANNED
    selected_metric: str = ""
    selected_score: float | None = None
    artifact_refs: dict[str, str] = Field(default_factory=dict)
    failure_reason: str | None = None


class WorkerManifest(StrictContract):
    worker_id: str
    run_id: str
    platform: WorkerPlatform
    environment: dict[str, Any] = Field(default_factory=dict)
    assigned_experiment_ids: list[str] = Field(default_factory=list)
    completed_experiment_ids: list[str] = Field(default_factory=list)
    registered_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class WorkerExperimentRefs(StrictContract):
    worker_id: str
    run_id: str
    experiment_ids: list[str] = Field(default_factory=list)
    package_ids: list[str] = Field(default_factory=list)
    artifact_refs: dict[str, str] = Field(default_factory=dict)


class WorkerImportReport(StrictContract):
    package_id: str
    worker_id: str
    run_id: str
    status: str
    checksum_verified: bool
    compatibility_checks: dict[str, bool] = Field(default_factory=dict)
    rejected_files: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    accepted_experiment_ids: list[str] = Field(default_factory=list)
    idempotent_skip: bool = False
    imported_at: str = Field(default_factory=utc_now_iso)


class EnsembleManifest(StrictContract):
    ensemble_id: str
    run_id: str
    input_experiment_ids: list[str]
    input_model_types: list[str]
    validation_compatible: bool
    dataset_hash: str
    split_hash: str
    class_ordering: list[str] = Field(default_factory=list)
    method: EnsembleStrategy
    code_version: str
    selected_metric: str
    selected_score: float
    created_at: str = Field(default_factory=utc_now_iso)


class BlendConfig(StrictContract):
    ensemble_id: str
    included_models: list[str]
    weights: list[float]
    averaging_strategy: EnsembleStrategy
    meta_model_settings: dict[str, Any] = Field(default_factory=dict)
    validation_methodology: str = "oof_cv"


class ChampionManifest(StrictContract):
    run_id: str
    source_type: ChampionSourceType
    source_id: str
    selected_metric: str
    metric_direction: MetricDirection
    selected_score: float
    validation_metrics: dict[str, float]
    artifact_refs: dict[str, str]
    rationale: str
    previous_source_id: str | None = None
    previous_source_type: ChampionSourceType | None = None
    promoted_at: str = Field(default_factory=utc_now_iso)


class PromotionRecord(StrictContract):
    action: str
    run_id: str
    source_type: ChampionSourceType
    source_id: str
    selected_metric: str
    selected_score: float
    previous_source_id: str | None = None
    rationale: str
    timestamp: str = Field(default_factory=utc_now_iso)


class SubmissionSchemaSpec(StrictContract):
    id_column: str
    target_columns: list[str]
    expected_rows: int
    probabilities_required: bool = False
    allow_nan: bool = False


class SubmissionValidationReport(StrictContract):
    submission_id: str
    is_valid: bool
    checks: dict[str, bool]
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    row_count: int = 0
    columns: list[str] = Field(default_factory=list)
    checked_at: str = Field(default_factory=utc_now_iso)


class SubmissionManifest(StrictContract):
    submission_id: str
    run_id: str
    source_type: ChampionSourceType
    source_id: str
    dataset_hash: str
    generated_at: str = Field(default_factory=utc_now_iso)
    file_sha256: str
    schema_spec: SubmissionSchemaSpec
    config_ref: str
    is_valid: bool


class ReproductionManifest(StrictContract):
    bundle_id: str
    run_id: str
    source_type: ChampionSourceType
    source_id: str
    submission_id: str | None = None
    competition_id: str
    code_version: str
    dependency_lock_hash: str
    dataset_hash: str
    split_hash: str
    expected_metric: str
    expected_score: float
    expected_submission_sha256: str | None = None
    included_files: dict[str, str] = Field(default_factory=dict)
    rtol: float = 1e-4
    atol: float = 1e-5
    created_at: str = Field(default_factory=utc_now_iso)


class VerificationReport(StrictContract):
    bundle_id: str
    run_id: str
    verified: bool
    compared_artifacts: list[str]
    max_oof_abs_diff: float = 0.0
    max_test_abs_diff: float = 0.0
    metric_diff: float = 0.0
    rtol: float = 1e-4
    atol: float = 1e-5
    errors: list[str] = Field(default_factory=list)
    verified_at: str = Field(default_factory=utc_now_iso)


class OutgoingPackageManifest(StrictContract):
    package_id: str
    direction: PackageDirection = PackageDirection.OUTGOING
    run_id: str
    experiment_id: str
    destination_worker_id: str
    destination_platform: WorkerPlatform
    dataset_hash: str
    split_hash: str
    code_version: str
    created_at: str = Field(default_factory=utc_now_iso)


class InputSpec(StrictContract):
    competition_id: str
    modality: DataModality
    logical_files: dict[str, str]
    id_column: str
    target_columns: list[str]
    group_column: str | None = None
    time_column: str | None = None
    kaggle_dataset_slug: str | None = None


class IncomingWorkerManifest(StrictContract):
    package_id: str
    direction: PackageDirection = PackageDirection.INCOMING
    worker_id: str
    platform: WorkerPlatform
    run_id: str
    experiment_ids: list[str]
    dataset_hash: str
    split_hash: str
    code_version: str
    environment_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
