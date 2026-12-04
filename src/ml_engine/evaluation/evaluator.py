from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from ml_engine.core.enums import MetricDirection
from ml_engine.evaluation.metrics import compute_all_task_metrics
from ml_engine.evaluation.oof import extract_prediction_matrix
from ml_engine.problem.spec import ProblemSpec


@dataclass
class EvaluationSummary:
    selected_metric: str
    metric_direction: MetricDirection
    selected_score: float
    overall_metrics: dict[str, float]
    fold_metrics_df: pd.DataFrame
    fold_score_std: float

    def to_metrics_json(self) -> dict[str, Any]:
        return {
            "selected_metric": self.selected_metric,
            "metric_direction": self.metric_direction.value,
            "selected_score": self.selected_score,
            "fold_score_std": self.fold_score_std,
            "overall_metrics": self.overall_metrics,
        }


def evaluate_cv_predictions(
    oof_df: pd.DataFrame,
    train_df: pd.DataFrame,
    problem: ProblemSpec,
) -> EvaluationSummary:
    id_to_idx = {str(sid): i for i, sid in enumerate(train_df[problem.id_column].astype(str).tolist())}
    oof_positions = [id_to_idx[str(sid)] for sid in oof_df["sample_id"].astype(str).tolist()]
    if len(problem.target_columns) == 1:
        y_true_all = train_df[problem.target_columns[0]].iloc[oof_positions].to_numpy()
    else:
        y_true_all = train_df[problem.target_columns].iloc[oof_positions].to_numpy()

    y_pred_all = extract_prediction_matrix(oof_df, problem)
    overall = compute_all_task_metrics(
        y_true=y_true_all,
        y_pred=y_pred_all,
        task_type=problem.task_type,
        class_ordering=problem.class_ordering,
        primary_metric=problem.metric,
    )

    fold_rows: list[dict[str, Any]] = []
    for fold_val in sorted(oof_df["fold"].unique().tolist()):
        mask = (oof_df["fold"] == fold_val).to_numpy()
        y_fold_true = y_true_all[mask]
        y_fold_pred = y_pred_all[mask]
        f_metrics = compute_all_task_metrics(
            y_true=y_fold_true,
            y_pred=y_fold_pred,
            task_type=problem.task_type,
            class_ordering=problem.class_ordering,
            primary_metric=problem.metric,
        )
        row: dict[str, Any] = {"fold": int(fold_val), "sample_count": int(mask.sum())}
        row.update(f_metrics)
        fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    selected_score = float(overall[problem.metric])
    fold_std = (
        round(float(fold_df[problem.metric].std(ddof=0)), 8)
        if not fold_df.empty and problem.metric in fold_df.columns
        else 0.0
    )
    return EvaluationSummary(
        selected_metric=problem.metric,
        metric_direction=problem.metric_direction,
        selected_score=selected_score,
        overall_metrics=overall,
        fold_metrics_df=fold_df,
        fold_score_std=fold_std,
    )
