from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ml_engine.core.enums import (
    DataModality,
    EnsembleStrategy,
    TaskType,
    ValidationStrategyType,
)
from ml_engine.core.exceptions import ConfigurationError


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: str = "data"
    artifacts_dir: str = "artifacts"
    outputs_dir: str = "outputs"


class ValidationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: ValidationStrategyType = ValidationStrategyType.KFOLD
    n_splits: int = Field(default=5, ge=2, le=50)
    shuffle: bool = True
    seed: int = 42
    group_column: str | None = None
    time_column: str | None = None
    purge_gap: int = Field(default=0, ge=0)


class PreprocessingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    numeric_imputer: str = "median"
    numeric_scaler: str = "standard"
    categorical_imputer: str = "most_frequent"
    categorical_encoder: str = "ordinal"
    image_size: list[int] = Field(default_factory=lambda: [64, 64])
    augment_train: bool = False
    signal_window_size: int = Field(default=64, ge=4)
    signal_stride: int = Field(default=32, ge=1)


class FeaturesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enable_tabular_interactions: bool = True
    enable_missing_indicators: bool = True
    enable_timeseries_stats: bool = True
    enable_timeseries_fft: bool = True
    timeseries_feature_profile: str = "generic"


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    save_models: bool = True
    save_preprocessing: bool = True
    save_checkpoints: bool = True
    batch_size: int = Field(default=64, ge=1)
    max_epochs: int = Field(default=15, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)


class OptimizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_trials: int = Field(default=15, ge=1)
    timeout_seconds: int = Field(default=600, ge=1)
    sampler: str = "tpe"


class EnsembleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_strategy: EnsembleStrategy = EnsembleStrategy.WEIGHTED
    allow_stacking: bool = True
    min_models: int = Field(default=2, ge=1)


class CompetitionOpsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deadline_utc: str | None = None
    reserve_inference_minutes: int = Field(default=30, ge=0)
    reserve_submission_minutes: int = Field(default=15, ge=0)
    max_daily_submissions: int = Field(default=5, ge=1)
    allow_external_data: bool = False
    allow_pretrained_weights: bool = True
    permitted_sources: list[str] = Field(default_factory=list)


class ReproductionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rtol: float = Field(default=1e-4, ge=0.0)
    atol: float = Field(default=1e-5, ge=0.0)


class DatasetInputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_path: str
    test_path: str
    sample_submission_path: str | None = None
    image_dir: str | None = None
    image_column: str | None = None
    signal_path: str | None = None
    test_signal_path: str | None = None
    auxiliary_paths: dict[str, str] = Field(default_factory=dict)
    dataset_version: str = "v1"
    kaggle_dataset_slug: str | None = None


class SubmissionContractConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id_column: str
    target_columns: list[str]
    probabilities: bool = False


class CompetitionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    competition_id: str = Field(min_length=1)
    title: str = ""
    task_type: TaskType
    modality: DataModality
    id_column: str = Field(min_length=1)
    target_columns: list[str] = Field(min_length=1)
    class_labels: list[str] = Field(default_factory=list)
    metric: str = Field(min_length=1)
    group_column: str | None = None
    time_column: str | None = None
    ignore_columns: list[str] = Field(default_factory=list)
    dataset: DatasetInputConfig
    submission: SubmissionContractConfig
    candidate_models: list[str] = Field(default_factory=lambda: ["linear", "random_forest"])

    @model_validator(mode="after")
    def validate_task_targets(self) -> CompetitionConfig:
        if (
            self.task_type in {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
            and len(self.target_columns) != 1
        ):
            raise ValueError(f"Task {self.task_type} requires exactly one target column")
        return self


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runtime_name: str = "local"
    platform: str = "local_victus"
    device_preference: str = "auto"
    cpu_fallback: bool = True
    max_cpu_workers: int = Field(default=4, ge=1)
    max_ram_gb: float = Field(default=20.0, gt=0.5)
    max_vram_gb: float = Field(default=8.0, ge=0.0)
    default_batch_size: int = Field(default=64, ge=1)
    min_batch_size: int = Field(default=8, ge=1)
    offline_mode: bool = False
    kaggle_input_root: str = "/kaggle/input"
    kaggle_working_root: str = "/kaggle/working"


class ModelSpecConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_family: str
    modality: str = "tabular"
    params: dict[str, Any] = Field(default_factory=dict)


class SearchSpaceParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    low: float | int | None = None
    high: float | int | None = None
    step: float | int | None = None
    log: bool = False
    choices: list[Any] = Field(default_factory=list)


class SearchSpaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_family: str
    parameters: dict[str, SearchSpaceParameter]


class EngineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_version: str = "1.3.0"
    seed: int = 42
    deterministic: bool = True
    paths: PathsConfig = Field(default_factory=PathsConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)
    competition_ops: CompetitionOpsConfig = Field(default_factory=CompetitionOpsConfig)
    reproduction: ReproductionConfig = Field(default_factory=ReproductionConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    competition: CompetitionConfig


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml_dict(path: Path, allow_empty: bool = False) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
    if parsed is None:
        if allow_empty:
            return {}
        raise ConfigurationError(
            f"Configuration file {path} is empty or an unpopulated pre-announcement placeholder"
        )
    if not isinstance(parsed, dict):
        raise ConfigurationError(f"Configuration root in {path} must be a mapping")
    return parsed


def load_runtime_config(path: Path) -> RuntimeConfig:
    data = load_yaml_dict(path)
    try:
        return RuntimeConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid runtime config {path}: {exc}") from exc


def load_model_config(path: Path) -> ModelSpecConfig:
    data = load_yaml_dict(path)
    try:
        return ModelSpecConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid model config {path}: {exc}") from exc


def load_search_space_config(path: Path) -> SearchSpaceConfig:
    data = load_yaml_dict(path)
    try:
        return SearchSpaceConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid search space config {path}: {exc}") from exc


def resolve_engine_config(
    competition_config_path: Path,
    defaults_path: Path | None = None,
    runtime_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> EngineConfig:
    merged: dict[str, Any] = {}
    if defaults_path is not None and defaults_path.exists():
        merged = deep_merge(merged, load_yaml_dict(defaults_path))
    comp_raw = load_yaml_dict(competition_config_path)
    if "competition" in comp_raw and isinstance(comp_raw["competition"], dict):
        merged = deep_merge(merged, comp_raw)
    else:
        top_keys = {
            "engine_version",
            "seed",
            "deterministic",
            "paths",
            "validation",
            "preprocessing",
            "features",
            "training",
            "optimization",
            "ensemble",
            "competition_ops",
            "reproduction",
            "runtime",
        }
        comp_fields = {k: v for k, v in comp_raw.items() if k not in top_keys}
        engine_fields = {k: v for k, v in comp_raw.items() if k in top_keys}
        merged = deep_merge(merged, engine_fields)
        merged["competition"] = comp_fields
    if runtime_path is not None and runtime_path.exists():
        merged["runtime"] = deep_merge(merged.get("runtime", {}), load_yaml_dict(runtime_path))
    if overrides:
        merged = deep_merge(merged, overrides)
    comp_section = merged.get("competition", {})
    val_section = merged.setdefault("validation", {})
    if comp_section.get("group_column") and not val_section.get("group_column"):
        val_section["group_column"] = comp_section["group_column"]
    if comp_section.get("time_column") and not val_section.get("time_column"):
        val_section["time_column"] = comp_section["time_column"]
    try:
        return EngineConfig.model_validate(merged)
    except ValidationError as exc:
        raise ConfigurationError(f"Engine configuration validation failed: {exc}") from exc
