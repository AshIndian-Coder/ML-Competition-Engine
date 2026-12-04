from __future__ import annotations

from typing import Any

from ml_engine.core.config import EngineConfig
from ml_engine.core.enums import DataModality, TaskType, ValidationStrategyType


def analyze_problem(
    engine_config: EngineConfig,
    data_profile: dict[str, Any],
) -> dict[str, Any]:
    comp = engine_config.competition
    recommendations: list[dict[str, str]] = []

    if comp.time_column:
        suggested_val = ValidationStrategyType.PURGED_TEMPORAL.value
        recommendations.append(
            {
                "area": "validation",
                "suggestion": suggested_val,
                "reason": f"Temporal column {comp.time_column!r} is configured; temporal splitting avoids lookahead leakage.",
            }
        )
    elif comp.group_column:
        suggested_val = (
            ValidationStrategyType.STRATIFIED_GROUP_KFOLD.value
            if comp.task_type in {TaskType.BINARY, TaskType.MULTICLASS}
            else ValidationStrategyType.GROUP_KFOLD.value
        )
        recommendations.append(
            {
                "area": "validation",
                "suggestion": suggested_val,
                "reason": f"Group column {comp.group_column!r} is present; group-aware CV prevents entity leakage.",
            }
        )
    elif comp.task_type in {TaskType.BINARY, TaskType.MULTICLASS}:
        suggested_val = ValidationStrategyType.STRATIFIED_KFOLD.value
        recommendations.append(
            {
                "area": "validation",
                "suggestion": suggested_val,
                "reason": "Classification task benefits from class-stratified folds.",
            }
        )
    else:
        suggested_val = ValidationStrategyType.KFOLD.value

    target_summary = data_profile.get("target_summary", {})
    if target_summary.get("is_imbalanced"):
        recommendations.append(
            {
                "area": "imbalance",
                "suggestion": "stratified_splits_and_calibrated_probabilities",
                "reason": f"Minority class ratio is {target_summary.get('minority_ratio')}.",
            }
        )

    if comp.modality == DataModality.TABULAR:
        suggested_models = ["linear", "random_forest", "lightgbm", "xgboost", "catboost"]
    elif comp.modality == DataModality.TIMESERIES:
        suggested_models = ["feature_based", "cnn_1d"]
    else:
        suggested_models = ["cnn", "resnet", "efficientnet"]

    return {
        "competition_id": comp.competition_id,
        "configured_validation_strategy": engine_config.validation.strategy.value,
        "recommended_validation_strategy": suggested_val,
        "official_metric": comp.metric,
        "recommended_candidate_models": suggested_models,
        "human_review_required": True,
        "overrides_applied": False,
        "recommendations": recommendations,
    }
