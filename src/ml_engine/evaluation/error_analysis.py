from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from ml_engine.core.enums import TaskType
from ml_engine.evaluation.oof import extract_prediction_matrix
from ml_engine.models.base import encode_targets
from ml_engine.problem.spec import ProblemSpec


def generate_error_analysis(
    oof_df: pd.DataFrame,
    train_df: pd.DataFrame,
    problem: ProblemSpec,
) -> dict[str, Any]:
    id_to_idx = {str(sid): i for i, sid in enumerate(train_df[problem.id_column].astype(str).tolist())}
    positions = [id_to_idx[str(sid)] for sid in oof_df["sample_id"].astype(str).tolist()]
    preds = extract_prediction_matrix(oof_df, problem)

    if problem.task_type == TaskType.REGRESSION:
        truth = train_df[problem.target_columns[0]].iloc[positions].to_numpy(dtype=np.float64)
        residuals = truth - preds.reshape(-1)
        abs_err = np.abs(residuals)
        worst_order = np.argsort(-abs_err)[:5]
        return {
            "task_type": problem.task_type.value,
            "residual_mean": round(float(np.mean(residuals)), 6),
            "residual_std": round(float(np.std(residuals)), 6),
            "abs_error_p90": round(float(np.percentile(abs_err, 90)), 6),
            "worst_samples": [
                {
                    "sample_id": str(oof_df["sample_id"].iloc[int(i)]),
                    "abs_error": round(float(abs_err[int(i)]), 6),
                }
                for i in worst_order
            ],
        }

    if problem.task_type == TaskType.MULTILABEL:
        truth_ml = train_df[problem.target_columns].iloc[positions].to_numpy(dtype=np.int64)
        hard = (preds >= 0.5).astype(np.int64)
        per_label_acc = {
            col: round(float(np.mean(truth_ml[:, j] == hard[:, j])), 6)
            for j, col in enumerate(problem.target_columns)
        }
        return {"task_type": problem.task_type.value, "per_label_accuracy": per_label_acc}

    truth_raw = train_df[problem.target_columns[0]].iloc[positions].to_numpy()
    truth_idx = encode_targets(truth_raw, problem.task_type, problem.class_ordering)
    pred_idx = np.argmax(preds, axis=1)
    labels = list(range(len(problem.class_ordering)))
    cm = confusion_matrix(truth_idx, pred_idx, labels=labels)
    cls_rep = classification_report(
        truth_idx,
        pred_idx,
        labels=labels,
        target_names=problem.class_ordering,
        output_dict=True,
        zero_division=0,
    )
    false_negative_summary = {
        class_name: {
            "count": int(cm[class_idx].sum() - cm[class_idx, class_idx]),
            "rate": round(
                float((cm[class_idx].sum() - cm[class_idx, class_idx]) / max(cm[class_idx].sum(), 1)), 6
            ),
            "predicted_as": {
                problem.class_ordering[pred_idx]: int(count)
                for pred_idx, count in enumerate(cm[class_idx])
                if pred_idx != class_idx and count > 0
            },
        }
        for class_idx, class_name in enumerate(problem.class_ordering)
    }
    return {
        "task_type": problem.task_type.value,
        "class_ordering": problem.class_ordering,
        "confusion_matrix": cm.tolist(),
        "per_class_diagnostics": cls_rep,
        "false_negative_summary": false_negative_summary,
    }
