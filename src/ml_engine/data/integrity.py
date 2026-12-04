from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.exceptions import DataIntegrityError
from ml_engine.data.io import LoadedDatasetBundle


@dataclass
class IntegrityReport:
    passed: bool
    train_rows: int
    test_rows: int
    duplicate_train_ids: int
    duplicate_test_ids: int
    overlapping_train_test_ids: int
    infinite_numeric_cells: int
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _count_infinite_values(df: pd.DataFrame) -> int:
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return 0
    arr = numeric_df.to_numpy(dtype=np.float64, copy=False)
    return int(np.isinf(arr).sum())


def run_integrity_checks(
    bundle: LoadedDatasetBundle,
    competition: CompetitionConfig,
    strict: bool = True,
) -> IntegrityReport:
    errors: list[str] = []
    warnings: list[str] = []
    id_col = competition.id_column
    train_df = bundle.train_df
    test_df = bundle.test_df

    if train_df.empty:
        errors.append("Training dataset is empty")
    if test_df.empty:
        errors.append("Test dataset is empty")

    if train_df[id_col].isna().any():
        errors.append(f"Training ID column {id_col!r} contains null values")
    if test_df[id_col].isna().any():
        errors.append(f"Test ID column {id_col!r} contains null values")

    dup_train = int(train_df[id_col].duplicated().sum())
    dup_test = int(test_df[id_col].duplicated().sum())
    if dup_train > 0:
        errors.append(f"Duplicate sample IDs in train dataset: {dup_train}")
    if dup_test > 0:
        errors.append(f"Duplicate sample IDs in test dataset: {dup_test}")

    train_ids = set(train_df[id_col].astype(str).tolist())
    test_ids = set(test_df[id_col].astype(str).tolist())
    overlap = len(train_ids.intersection(test_ids))
    if overlap > 0:
        errors.append(f"Train and test datasets share {overlap} overlapping sample IDs")

    inf_count = _count_infinite_values(train_df) + _count_infinite_values(test_df)
    if inf_count > 0:
        errors.append(f"Detected {inf_count} infinite numeric values across datasets")

    if bundle.train_arrays is not None:
        if len(bundle.train_arrays) != len(train_df):
            errors.append(
                f"Train array count ({len(bundle.train_arrays)}) does not match train table rows ({len(train_df)})"
            )
        if np.isnan(bundle.train_arrays).any() or np.isinf(bundle.train_arrays).any():
            errors.append("Train array tensor contains NaN or Inf values")

    if bundle.test_arrays is not None:
        if len(bundle.test_arrays) != len(test_df):
            errors.append(
                f"Test array count ({len(bundle.test_arrays)}) does not match test table rows ({len(test_df)})"
            )
        if np.isnan(bundle.test_arrays).any() or np.isinf(bundle.test_arrays).any():
            errors.append("Test array tensor contains NaN or Inf values")

    if bundle.sample_submission_df is not None:
        sub_id_col = competition.submission.id_column
        if sub_id_col not in bundle.sample_submission_df.columns:
            errors.append(f"Sample submission missing ID column {sub_id_col!r}")
        elif len(bundle.sample_submission_df) != len(test_df):
            errors.append(
                f"Sample submission row count ({len(bundle.sample_submission_df)}) != test row count ({len(test_df)})"
            )

    high_missing = [col for col in train_df.columns if float(train_df[col].isna().mean()) > 0.8]
    if high_missing:
        warnings.append(f"Columns with >80% missing values: {high_missing}")

    passed = len(errors) == 0
    report = IntegrityReport(
        passed=passed,
        train_rows=len(train_df),
        test_rows=len(test_df),
        duplicate_train_ids=dup_train,
        duplicate_test_ids=dup_test,
        overlapping_train_test_ids=overlap,
        infinite_numeric_cells=inf_count,
        warnings=warnings,
        errors=errors,
    )
    if strict and not passed:
        raise DataIntegrityError(
            f"Dataset integrity checks failed: {'; '.join(errors)}",
            details={"errors": errors, "warnings": warnings},
        )
    return report
