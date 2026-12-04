from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from ml_engine.core.enums import MetricDirection, TaskType
from ml_engine.core.exceptions import ConfigurationError
from ml_engine.models.base import encode_targets
from ml_engine.problem.spec import resolve_metric_direction


def is_better_score(candidate: float, reference: float, direction: MetricDirection) -> bool:
    if direction == MetricDirection.MAXIMIZE:
        return candidate > reference
    return candidate < reference


def compute_metric(
    metric_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: TaskType,
    class_ordering: list[str] | None = None,
) -> float:
    classes = list(class_ordering or [])
    key = metric_name.strip().lower()
    preds = np.asarray(y_pred, dtype=np.float64)

    if task_type == TaskType.REGRESSION:
        truth = np.asarray(y_true, dtype=np.float64).reshape(-1)
        flat_pred = preds.reshape(-1)
        if key == "rmse":
            return float(np.sqrt(mean_squared_error(truth, flat_pred)))
        if key == "mse":
            return float(mean_squared_error(truth, flat_pred))
        if key == "mae":
            return float(mean_absolute_error(truth, flat_pred))
        if key == "r2":
            return float(r2_score(truth, flat_pred))
        if key == "rmsle":
            safe_t = np.log1p(np.maximum(truth, 0.0))
            safe_p = np.log1p(np.maximum(flat_pred, 0.0))
            return float(np.sqrt(mean_squared_error(safe_t, safe_p)))
        raise ConfigurationError(f"Unsupported regression metric: {metric_name}")

    if task_type == TaskType.MULTILABEL:
        truth_ml = np.asarray(y_true, dtype=np.int64)
        clipped = np.clip(preds, 1e-12, 1.0 - 1e-12)
        hard = (clipped >= 0.5).astype(np.int64)
        if key == "roc_auc_macro":
            return float(roc_auc_score(truth_ml, clipped, average="macro"))
        if key == "log_loss":
            losses = [
                log_loss(truth_ml[:, j], clipped[:, j], labels=[0, 1]) for j in range(truth_ml.shape[1])
            ]
            return float(np.mean(losses))
        if key == "f1_macro":
            return float(f1_score(truth_ml, hard, average="macro", zero_division=0))
        if key == "f1_micro":
            return float(f1_score(truth_ml, hard, average="micro", zero_division=0))
        raise ConfigurationError(f"Unsupported multilabel metric: {metric_name}")

    y_idx = encode_targets(y_true, task_type, classes)
    if preds.ndim == 1:
        proba = np.column_stack([1.0 - preds, preds])
    else:
        proba = np.clip(preds, 1e-12, 1.0 - 1e-12)
        proba = proba / np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
    pred_idx = np.argmax(proba, axis=1)

    if task_type == TaskType.BINARY:
        pos_prob = proba[:, 1]
        if key == "roc_auc":
            if len(np.unique(y_idx)) < 2:
                return 0.5
            return float(roc_auc_score(y_idx, pos_prob))
        if key == "pr_auc":
            if len(np.unique(y_idx)) < 2:
                return 0.0
            return float(average_precision_score(y_idx, pos_prob))
        if key == "log_loss":
            return float(log_loss(y_idx, proba, labels=[0, 1]))
        if key == "accuracy":
            return float(accuracy_score(y_idx, pred_idx))
        if key == "f1":
            return float(f1_score(y_idx, pred_idx, zero_division=0))
        raise ConfigurationError(f"Unsupported binary metric: {metric_name}")

    all_labels = list(range(len(classes)))
    if key == "log_loss":
        return float(log_loss(y_idx, proba, labels=all_labels))
    if key == "accuracy":
        return float(accuracy_score(y_idx, pred_idx))
    if key == "f1_macro":
        return float(f1_score(y_idx, pred_idx, average="macro", zero_division=0))
    if key == "f1_weighted":
        return float(f1_score(y_idx, pred_idx, average="weighted", zero_division=0))
    if key == "roc_auc_ovr":
        if len(np.unique(y_idx)) < len(all_labels):
            return 0.5
        return float(roc_auc_score(y_idx, proba, multi_class="ovr", labels=all_labels))
    raise ConfigurationError(f"Unsupported multiclass metric: {metric_name}")


def compute_all_task_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: TaskType,
    class_ordering: list[str] | None = None,
    primary_metric: str | None = None,
) -> dict[str, float]:
    if task_type == TaskType.REGRESSION:
        metric_names = ["rmse", "mae", "r2"]
    elif task_type == TaskType.BINARY:
        metric_names = ["roc_auc", "log_loss", "f1", "accuracy"]
    elif task_type == TaskType.MULTICLASS:
        metric_names = ["log_loss", "accuracy", "f1_macro"]
    else:
        metric_names = ["log_loss", "f1_macro", "f1_micro"]

    if primary_metric and primary_metric.lower() not in metric_names:
        resolve_metric_direction(primary_metric)
        metric_names.insert(0, primary_metric.lower())

    results: dict[str, float] = {}
    for name in metric_names:
        results[name] = round(compute_metric(name, y_true, y_pred, task_type, class_ordering), 8)
    return results
