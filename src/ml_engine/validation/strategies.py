from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from ml_engine.core.config import ValidationConfig
from ml_engine.core.enums import TaskType, ValidationStrategyType
from ml_engine.core.exceptions import SplitCompatibilityError


@dataclass
class GeneratedSplits:
    fold_assignments: pd.DataFrame
    fold_pairs: list[tuple[np.ndarray, np.ndarray]]
    is_temporal: bool
    custom_payload: dict[str, Any] | None = None


def generate_splits(
    train_df: pd.DataFrame,
    id_column: str,
    target_columns: list[str],
    task_type: TaskType,
    validation_config: ValidationConfig,
) -> GeneratedSplits:
    n_samples = len(train_df)
    n_splits = validation_config.n_splits
    if n_samples < n_splits * 2:
        raise SplitCompatibilityError(f"Dataset has {n_samples} rows, insufficient for n_splits={n_splits}")

    strategy = validation_config.strategy
    sample_ids = train_df[id_column].astype(str).to_numpy()
    indices = np.arange(n_samples)

    if strategy in {ValidationStrategyType.TIMESERIES_SPLIT, ValidationStrategyType.PURGED_TEMPORAL}:
        time_col = validation_config.time_column
        if time_col and time_col in train_df.columns:
            order = np.argsort(train_df[time_col].to_numpy(), kind="mergesort")
        else:
            order = indices.copy()
        tss = TimeSeriesSplit(n_splits=n_splits)
        fold_col = np.full(n_samples, -1, dtype=np.int64)
        fold_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        custom_folds: dict[str, dict[str, list[str]]] = {}
        purge_gap = validation_config.purge_gap if strategy == ValidationStrategyType.PURGED_TEMPORAL else 0
        for fold_idx, (rel_tr, rel_va) in enumerate(tss.split(order)):
            if purge_gap > 0:
                cutoff = len(rel_tr) - purge_gap
                if cutoff <= 0:
                    raise SplitCompatibilityError(
                        f"purge_gap={purge_gap} leaves zero training rows for fold {fold_idx}"
                    )
                rel_tr = rel_tr[:cutoff]
            tr_idx = order[rel_tr]
            va_idx = order[rel_va]
            fold_col[va_idx] = fold_idx
            fold_pairs.append((tr_idx, va_idx))
            custom_folds[str(fold_idx)] = {
                "train_ids": sample_ids[tr_idx].tolist(),
                "val_ids": sample_ids[va_idx].tolist(),
            }
        assignments = pd.DataFrame({"sample_id": sample_ids, "fold": fold_col})
        return GeneratedSplits(
            fold_assignments=assignments,
            fold_pairs=fold_pairs,
            is_temporal=True,
            custom_payload={
                "strategy": strategy.value,
                "purge_gap": purge_gap,
                "folds": custom_folds,
            },
        )

    fold_col = np.full(n_samples, -1, dtype=np.int64)
    fold_pairs = []

    if strategy == ValidationStrategyType.KFOLD:
        splitter = KFold(
            n_splits=n_splits,
            shuffle=validation_config.shuffle,
            random_state=validation_config.seed if validation_config.shuffle else None,
        )
        split_iter = splitter.split(indices)
    elif strategy == ValidationStrategyType.STRATIFIED_KFOLD:
        if task_type not in {TaskType.BINARY, TaskType.MULTICLASS}:
            raise SplitCompatibilityError(
                f"StratifiedKFold is only valid for binary/multiclass tasks, got {task_type}"
            )
        y_vals = train_df[target_columns[0]].astype(str).to_numpy()
        splitter_skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=validation_config.shuffle,
            random_state=validation_config.seed if validation_config.shuffle else None,
        )
        split_iter = splitter_skf.split(indices, y_vals)
    elif strategy == ValidationStrategyType.GROUP_KFOLD:
        gcol = validation_config.group_column
        if not gcol or gcol not in train_df.columns:
            raise SplitCompatibilityError("GroupKFold requires a valid group_column")
        groups = train_df[gcol].astype(str).to_numpy()
        if len(np.unique(groups)) < n_splits:
            raise SplitCompatibilityError("Unique groups fewer than n_splits")
        splitter_gkf = GroupKFold(n_splits=n_splits)
        split_iter = splitter_gkf.split(indices, groups=groups)
    elif strategy == ValidationStrategyType.STRATIFIED_GROUP_KFOLD:
        gcol = validation_config.group_column
        if not gcol or gcol not in train_df.columns:
            raise SplitCompatibilityError("StratifiedGroupKFold requires a valid group_column")
        if task_type not in {TaskType.BINARY, TaskType.MULTICLASS}:
            raise SplitCompatibilityError("StratifiedGroupKFold requires binary or multiclass task")
        groups = train_df[gcol].astype(str).to_numpy()
        y_vals = train_df[target_columns[0]].astype(str).to_numpy()
        if len(np.unique(groups)) < n_splits:
            raise SplitCompatibilityError("Unique groups fewer than n_splits")
        splitter_sgkf = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=validation_config.shuffle,
            random_state=validation_config.seed if validation_config.shuffle else None,
        )
        split_iter = splitter_sgkf.split(indices, y_vals, groups)
    else:
        raise SplitCompatibilityError(f"Unsupported validation strategy: {strategy}")

    for fold_idx, (tr_idx, va_idx) in enumerate(split_iter):
        fold_col[va_idx] = fold_idx
        fold_pairs.append((tr_idx, va_idx))

    assignments = pd.DataFrame({"sample_id": sample_ids, "fold": fold_col})
    return GeneratedSplits(
        fold_assignments=assignments,
        fold_pairs=fold_pairs,
        is_temporal=False,
        custom_payload=None,
    )
