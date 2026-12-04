from __future__ import annotations

import numpy as np
import pandas as pd

from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import DataValidationError
from ml_engine.problem.spec import ProblemSpec


def build_oof_dataframe(
    sample_ids: list[str] | np.ndarray,
    folds: np.ndarray,
    predictions: np.ndarray,
    problem: ProblemSpec,
) -> pd.DataFrame:
    pred_cols = problem.prediction_column_names()
    pred_arr = np.asarray(predictions, dtype=np.float64)
    if pred_arr.ndim == 1:
        pred_arr = pred_arr.reshape(-1, 1)
    if pred_arr.shape[1] != len(pred_cols):
        raise DataValidationError(
            f"OOF prediction columns ({pred_arr.shape[1]}) do not match expected {pred_cols}"
        )
    frame = pd.DataFrame(
        {
            "sample_id": [str(sid) for sid in sample_ids],
            "fold": np.asarray(folds, dtype=np.int64),
        }
    )
    for idx, col in enumerate(pred_cols):
        frame[col] = pred_arr[:, idx]
    return frame


def build_test_prediction_dataframe(
    sample_ids: list[str] | np.ndarray,
    predictions: np.ndarray,
    problem: ProblemSpec,
) -> pd.DataFrame:
    pred_cols = problem.prediction_column_names()
    pred_arr = np.asarray(predictions, dtype=np.float64)
    if pred_arr.ndim == 1:
        pred_arr = pred_arr.reshape(-1, 1)
    if pred_arr.shape[1] != len(pred_cols):
        raise DataValidationError(
            f"Test prediction columns ({pred_arr.shape[1]}) do not match expected {pred_cols}"
        )
    frame = pd.DataFrame(
        {
            "sample_id": [str(sid) for sid in sample_ids],
            "row_order": np.arange(len(sample_ids), dtype=np.int64),
        }
    )
    for idx, col in enumerate(pred_cols):
        frame[col] = pred_arr[:, idx]
    return frame


def extract_prediction_matrix(df: pd.DataFrame, problem: ProblemSpec) -> np.ndarray:
    pred_cols = problem.prediction_column_names()
    missing = [c for c in pred_cols if c not in df.columns]
    if missing:
        raise DataValidationError(f"Prediction columns missing: {missing}, expected {pred_cols}")
    mat = df[pred_cols].to_numpy(dtype=np.float64)
    if problem.task_type == TaskType.REGRESSION:
        return mat.reshape(-1)
    return mat


def validate_oof_predictions(
    oof_df: pd.DataFrame,
    fold_assignments: pd.DataFrame,
    problem: ProblemSpec,
) -> None:
    if "sample_id" not in oof_df.columns or "fold" not in oof_df.columns:
        raise DataValidationError("OOF predictions must contain 'sample_id' and 'fold' columns")
    if oof_df["sample_id"].duplicated().any():
        raise DataValidationError("OOF predictions contain duplicate sample_id entries")

    expected_rows = fold_assignments[fold_assignments["fold"] >= 0]
    expected_ids = expected_rows["sample_id"].astype(str).tolist()
    actual_ids = oof_df["sample_id"].astype(str).tolist()
    if set(expected_ids) != set(actual_ids) or len(expected_ids) != len(actual_ids):
        raise DataValidationError(
            f"Incomplete or mismatched OOF sample coverage: expected {len(expected_ids)} samples, got {len(actual_ids)}"
        )

    aligned_expected = expected_rows.set_index(expected_rows["sample_id"].astype(str))["fold"]
    aligned_actual = oof_df.set_index(oof_df["sample_id"].astype(str)).loc[aligned_expected.index]["fold"]
    if not np.array_equal(aligned_expected.to_numpy(dtype=np.int64), aligned_actual.to_numpy(dtype=np.int64)):
        raise DataValidationError("OOF fold values do not match persisted split fold assignments")

    pred_cols = problem.prediction_column_names()
    actual_pred_cols = [c for c in oof_df.columns if c not in {"sample_id", "fold"}]
    if actual_pred_cols != pred_cols:
        raise DataValidationError(
            f"OOF prediction columns {actual_pred_cols} violate canonical class/column ordering {pred_cols}"
        )

    vals = oof_df[pred_cols].to_numpy(dtype=np.float64)
    if np.isnan(vals).any() or np.isinf(vals).any():
        raise DataValidationError("OOF predictions contain NaN or infinite values")

    if problem.task_type in {TaskType.BINARY, TaskType.MULTICLASS}:
        if (vals < -1e-6).any() or (vals > 1.0 + 1e-6).any():
            raise DataValidationError("Classification OOF probabilities must lie in [0, 1]")
        row_sums = vals.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-3):
            raise DataValidationError("Classification OOF probabilities must sum to 1 across classes")
    elif problem.task_type == TaskType.MULTILABEL:
        if (vals < -1e-6).any() or (vals > 1.0 + 1e-6).any():
            raise DataValidationError("Multilabel OOF probabilities must lie in [0, 1]")


def validate_test_predictions(
    test_pred_df: pd.DataFrame,
    expected_test_ids: list[str],
    problem: ProblemSpec,
) -> None:
    if "sample_id" not in test_pred_df.columns:
        raise DataValidationError("Test predictions missing 'sample_id' column")
    if test_pred_df["sample_id"].duplicated().any():
        raise DataValidationError("Test predictions contain duplicate sample_id values")

    actual_ids = test_pred_df["sample_id"].astype(str).tolist()
    expected_str = [str(sid) for sid in expected_test_ids]
    if actual_ids != expected_str:
        if set(actual_ids) != set(expected_str):
            raise DataValidationError("Test prediction sample IDs do not match expected test IDs")

    pred_cols = problem.prediction_column_names()
    actual_pred_cols = [c for c in test_pred_df.columns if c not in {"sample_id", "row_order"}]
    if actual_pred_cols != pred_cols:
        raise DataValidationError(
            f"Test prediction columns {actual_pred_cols} violate canonical ordering {pred_cols}"
        )
    vals = test_pred_df[pred_cols].to_numpy(dtype=np.float64)
    if np.isnan(vals).any() or np.isinf(vals).any():
        raise DataValidationError("Test predictions contain NaN or infinite values")
