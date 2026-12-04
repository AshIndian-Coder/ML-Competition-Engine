from __future__ import annotations

import pandas as pd

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import FeatureColumnSpec, TargetSpec
from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import DataValidationError


def _semantic_type_for_series(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "categorical"


def verify_required_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    competition: CompetitionConfig,
) -> list[str]:
    if competition.id_column not in train_df.columns:
        raise DataValidationError(f"ID column {competition.id_column!r} missing from train dataset")
    if competition.id_column not in test_df.columns:
        raise DataValidationError(f"ID column {competition.id_column!r} missing from test dataset")
    for target_col in competition.target_columns:
        if target_col not in train_df.columns:
            raise DataValidationError(f"Target column {target_col!r} missing from train dataset")
        if target_col in test_df.columns:
            raise DataValidationError(
                f"Target column {target_col!r} unexpectedly present in unlabeled test dataset"
            )
    if competition.group_column and competition.group_column not in train_df.columns:
        raise DataValidationError(
            f"Configured group column {competition.group_column!r} missing from train dataset"
        )
    if competition.time_column and competition.time_column not in train_df.columns:
        raise DataValidationError(
            f"Configured time column {competition.time_column!r} missing from train dataset"
        )
    excluded = {
        competition.id_column,
        *competition.target_columns,
        *competition.ignore_columns,
    }
    if competition.group_column:
        excluded.add(competition.group_column)
    if competition.dataset.image_column:
        excluded.add(competition.dataset.image_column)
    train_features = [col for col in train_df.columns if col not in excluded]
    missing_in_test = [col for col in train_features if col not in test_df.columns]
    if missing_in_test:
        raise DataValidationError(f"Feature columns missing from test dataset: {missing_in_test}")
    return train_features


def infer_feature_schema(train_df: pd.DataFrame, feature_columns: list[str]) -> list[FeatureColumnSpec]:
    specs: list[FeatureColumnSpec] = []
    n_rows = max(len(train_df), 1)
    for col in feature_columns:
        series = train_df[col]
        missing_frac = float(series.isna().sum()) / float(n_rows)
        specs.append(
            FeatureColumnSpec(
                name=col,
                dtype=str(series.dtype),
                semantic_type=_semantic_type_for_series(series),
                nullable=bool(series.isna().any()),
                missing_fraction=round(missing_frac, 6),
                cardinality=int(series.nunique(dropna=True)),
            )
        )
    return specs


def infer_target_spec(train_df: pd.DataFrame, competition: CompetitionConfig) -> TargetSpec:
    target_cols = competition.target_columns
    task_type = competition.task_type
    if task_type in {TaskType.BINARY, TaskType.MULTICLASS}:
        series = train_df[target_cols[0]]
        if series.isna().any():
            raise DataValidationError(f"Target column {target_cols[0]!r} contains missing values")
        observed = sorted({str(val) for val in series.tolist()})
        if competition.class_labels:
            configured = [str(item) for item in competition.class_labels]
            if set(observed) - set(configured):
                raise DataValidationError(
                    f"Observed classes {observed} exceed configured labels {configured}"
                )
            classes = sorted(configured)
        else:
            classes = observed
        if task_type == TaskType.BINARY and len(classes) != 2:
            raise DataValidationError(
                f"Binary classification requires exactly 2 classes, found {len(classes)}: {classes}"
            )
        if task_type == TaskType.MULTICLASS and len(classes) < 2:
            raise DataValidationError(
                f"Multiclass classification requires at least 2 classes, found {classes}"
            )
        return TargetSpec(
            columns=target_cols,
            task_type=task_type,
            classes=classes,
            dtype=str(series.dtype),
            verified=True,
        )
    if task_type == TaskType.MULTILABEL:
        for col in target_cols:
            if train_df[col].isna().any():
                raise DataValidationError(f"Multilabel target column {col!r} contains missing values")
        return TargetSpec(
            columns=target_cols,
            task_type=task_type,
            classes=list(target_cols),
            dtype="int64",
            verified=True,
        )
    series = train_df[target_cols[0]]
    if series.isna().any():
        raise DataValidationError(f"Regression target column {target_cols[0]!r} contains missing values")
    return TargetSpec(
        columns=target_cols,
        task_type=task_type,
        classes=[],
        dtype=str(series.dtype),
        verified=True,
    )
