from __future__ import annotations

import numpy as np
import pandas as pd

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import SubmissionValidationReport
from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import SubmissionValidationError
from ml_engine.problem.spec import ProblemSpec


def validate_submission_dataframe(
    submission_id: str,
    submission_df: pd.DataFrame,
    competition: CompetitionConfig,
    problem: ProblemSpec,
    expected_ids: list[str],
    sample_submission_df: pd.DataFrame | None = None,
    strict: bool = False,
) -> SubmissionValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    id_col = competition.submission.id_column

    if sample_submission_df is not None:
        expected_columns = list(sample_submission_df.columns)
        expected_id_order = sample_submission_df[id_col].astype(str).tolist()
    else:
        expected_columns = [id_col, *competition.submission.target_columns]
        expected_id_order = [str(sid) for sid in expected_ids]

    actual_columns = list(submission_df.columns)
    schema_ok = actual_columns == expected_columns
    if not schema_ok:
        errors.append(f"Column schema mismatch: got {actual_columns}, expected {expected_columns}")

    row_count_ok = len(submission_df) == len(expected_id_order)
    if not row_count_ok:
        errors.append(f"Row count mismatch: got {len(submission_df)}, expected {len(expected_id_order)}")

    id_order_ok = False
    no_dup_ids = False
    if id_col in submission_df.columns:
        no_dup_ids = not bool(submission_df[id_col].duplicated().any())
        if not no_dup_ids:
            errors.append("Submission contains duplicate identifier values")
        actual_ids = submission_df[id_col].astype(str).tolist()
        id_order_ok = actual_ids == expected_id_order
        if not id_order_ok:
            errors.append("Submission sample IDs or ordering do not match expected sample submission order")
    else:
        errors.append(f"Missing identifier column {id_col!r}")

    target_cols = [c for c in expected_columns if c != id_col and c in submission_df.columns]
    no_missing_ok = True
    values_valid_ok = True

    if not target_cols:
        no_missing_ok = False
        values_valid_ok = False
        errors.append("No target prediction columns found in submission")
    else:
        if submission_df[target_cols].isna().any().any():
            no_missing_ok = False
            errors.append("Submission contains NaN/null predictions")

        num_check = submission_df[target_cols].select_dtypes(include=[np.number])
        if not num_check.empty and np.isinf(num_check.to_numpy(dtype=np.float64)).any():
            values_valid_ok = False
            errors.append("Submission contains infinite values")

        if competition.submission.probabilities and problem.task_type != TaskType.REGRESSION:
            try:
                prob_arr = submission_df[target_cols].to_numpy(dtype=np.float64)
                if (prob_arr < -1e-6).any() or (prob_arr > 1.0 + 1e-6).any():
                    values_valid_ok = False
                    errors.append("Probability submission contains values outside [0, 1]")
                if problem.task_type == TaskType.MULTICLASS and len(target_cols) > 1:
                    sums = prob_arr.sum(axis=1)
                    if not np.allclose(sums, 1.0, atol=1e-2):
                        values_valid_ok = False
                        errors.append("Multiclass probability columns do not sum to 1.0")
            except (TypeError, ValueError):
                values_valid_ok = False
                errors.append("Probability columns are not numeric")
        elif not competition.submission.probabilities and problem.task_type in {
            TaskType.BINARY,
            TaskType.MULTICLASS,
        }:
            observed_labels = {str(v) for v in submission_df[target_cols[0]].tolist()}
            allowed_labels = set(problem.class_ordering)
            if not observed_labels.issubset(allowed_labels):
                values_valid_ok = False
                errors.append(
                    f"Submission contains invalid class labels {observed_labels - allowed_labels}; allowed: {allowed_labels}"
                )

    checks = {
        "schema_match": schema_ok,
        "row_count_match": row_count_ok,
        "no_duplicate_ids": no_dup_ids,
        "id_ordering_match": id_order_ok,
        "no_missing_predictions": no_missing_ok,
        "prediction_values_valid": values_valid_ok,
    }
    is_valid = len(errors) == 0 and all(checks.values())
    report = SubmissionValidationReport(
        submission_id=submission_id,
        is_valid=is_valid,
        checks=checks,
        errors=errors,
        warnings=warnings,
        row_count=len(submission_df),
        columns=actual_columns,
    )
    if strict and not is_valid:
        raise SubmissionValidationError(
            f"Submission validation failed: {'; '.join(errors)}",
            details={"errors": errors},
        )
    return report
