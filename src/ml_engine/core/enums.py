from __future__ import annotations

from enum import StrEnum


class TaskType(StrEnum):
    BINARY = "binary"
    MULTICLASS = "multiclass"
    REGRESSION = "regression"
    MULTILABEL = "multilabel"


class DataModality(StrEnum):
    TABULAR = "tabular"
    TIMESERIES = "timeseries"
    VISION = "vision"
    SPECTROGRAM = "spectrogram"


class ValidationStrategyType(StrEnum):
    KFOLD = "kfold"
    STRATIFIED_KFOLD = "stratified_kfold"
    GROUP_KFOLD = "group_kfold"
    STRATIFIED_GROUP_KFOLD = "stratified_group_kfold"
    TIMESERIES_SPLIT = "timeseries_split"
    PURGED_TEMPORAL = "purged_temporal"


class RunStatus(StrEnum):
    INITIALIZED = "initialized"
    DATA_VALIDATED = "data_validated"
    SPLITS_READY = "splits_ready"
    RUNNING = "running"
    EVALUATED = "evaluated"
    ENSEMBLED = "ensembled"
    COMPLETED = "completed"
    FAILED = "failed"
    ARCHIVED = "archived"


class ExperimentStatus(StrEnum):
    PLANNED = "planned"
    ASSIGNED = "assigned"
    EXPORTED = "exported"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    IMPORTED = "imported"
    FAILED = "failed"
    REJECTED = "rejected"


class WorkerPlatform(StrEnum):
    LOCAL = "local"
    KAGGLE = "kaggle"
    GENERIC = "generic"


class ArtifactType(StrEnum):
    RUN_MANIFEST = "run_manifest"
    DATASET_MANIFEST = "dataset_manifest"
    SPLIT_MANIFEST = "split_manifest"
    FOLD_ASSIGNMENTS = "fold_assignments"
    EXPERIMENT_MANIFEST = "experiment_manifest"
    MODEL_MANIFEST = "model_manifest"
    OOF_PREDICTIONS = "oof_predictions"
    TEST_PREDICTIONS = "test_predictions"
    WORKER_MANIFEST = "worker_manifest"
    ENSEMBLE_MANIFEST = "ensemble_manifest"
    CHAMPION_MANIFEST = "champion_manifest"
    SUBMISSION = "submission"
    SUBMISSION_MANIFEST = "submission_manifest"
    REPRODUCTION_MANIFEST = "reproduction_manifest"
    REPRODUCTION_BUNDLE = "reproduction_bundle"


class PackageDirection(StrEnum):
    OUTGOING = "outgoing"
    INCOMING = "incoming"


class MetricDirection(StrEnum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class EnsembleStrategy(StrEnum):
    MEAN = "mean"
    WEIGHTED = "weighted"
    RANK_AVERAGE = "rank_average"
    STACKING = "stacking"


class ChampionSourceType(StrEnum):
    EXPERIMENT = "experiment"
    ENSEMBLE = "ensemble"
