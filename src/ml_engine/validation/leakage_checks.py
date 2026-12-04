from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_engine.core.exceptions import LeakageDetectedError


def verify_no_split_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_column: str,
    fold_pairs: list[tuple[np.ndarray, np.ndarray]],
    group_column: str | None = None,
    time_column: str | None = None,
) -> dict[str, Any]:
    train_ids = train_df[id_column].astype(str).to_numpy()
    test_ids = set(test_df[id_column].astype(str).tolist())
    if set(train_ids).intersection(test_ids):
        raise LeakageDetectedError("Train and test sample IDs overlap")

    seen_val_indices: set[int] = set()
    for fold_idx, (tr_idx, va_idx) in enumerate(fold_pairs):
        tr_set = set(int(i) for i in tr_idx)
        va_set = set(int(i) for i in va_idx)
        if tr_set.intersection(va_set):
            raise LeakageDetectedError(f"Fold {fold_idx} has overlapping train and validation indices")
        if seen_val_indices.intersection(va_set):
            raise LeakageDetectedError(f"Fold {fold_idx} reuses validation samples from an earlier fold")
        seen_val_indices.update(va_set)

        tr_sample_ids = set(train_ids[tr_idx].tolist())
        va_sample_ids = set(train_ids[va_idx].tolist())
        if tr_sample_ids.intersection(va_sample_ids):
            raise LeakageDetectedError(f"Fold {fold_idx} has overlapping train and validation sample IDs")

        if group_column and group_column in train_df.columns:
            groups = train_df[group_column].astype(str).to_numpy()
            tr_groups = set(groups[tr_idx].tolist())
            va_groups = set(groups[va_idx].tolist())
            if tr_groups.intersection(va_groups):
                raise LeakageDetectedError(
                    f"Group leakage detected in fold {fold_idx} on column {group_column!r}"
                )

        if time_column and time_column in train_df.columns:
            times = train_df[time_column].to_numpy()
            if times[tr_idx].max() > times[va_idx].min():
                raise LeakageDetectedError(
                    f"Temporal lookahead leakage detected in fold {fold_idx} on column {time_column!r}"
                )

    return {
        "leakage_free": True,
        "folds_checked": len(fold_pairs),
        "total_validation_samples": len(seen_val_indices),
    }


def verify_preprocessor_fold_scope(
    fitted_sample_count: int,
    expected_fold_train_count: int,
) -> None:
    if fitted_sample_count != expected_fold_train_count:
        raise LeakageDetectedError(
            f"Preprocessor fitted on {fitted_sample_count} samples, expected {expected_fold_train_count} fold training samples"
        )
