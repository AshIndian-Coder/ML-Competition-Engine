from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_engine.core.contracts import ModelManifest
from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ModelAdapterError
from ml_engine.models.base import BaseModelAdapter

REGISTERED_MODELS = (
    "dummy",
    "linear",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
    "feature_based",
    "cnn_1d",
    "cnn",
    "resnet",
    "efficientnet",
)


def list_registered_models() -> list[str]:
    return list(REGISTERED_MODELS)


def create_model_adapter(
    model_family: str,
    task_type: TaskType,
    params: dict[str, Any] | None = None,
    class_ordering: list[str] | None = None,
) -> BaseModelAdapter:
    key = model_family.strip().lower()
    if key == "dummy":
        from ml_engine.training.baseline import DummyModelAdapter

        return DummyModelAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "linear":
        from ml_engine.models.tabular.linear import LinearModelAdapter

        return LinearModelAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "random_forest":
        from ml_engine.models.tabular.random_forest import RandomForestAdapter

        return RandomForestAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "xgboost":
        from ml_engine.models.tabular.xgboost import XGBoostAdapter

        return XGBoostAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "lightgbm":
        from ml_engine.models.tabular.lightgbm import LightGBMAdapter

        return LightGBMAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "catboost":
        from ml_engine.models.tabular.catboost import CatBoostAdapter

        return CatBoostAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "feature_based":
        from ml_engine.models.timeseries.feature_based import TimeSeriesFeatureModelAdapter

        return TimeSeriesFeatureModelAdapter(
            task_type=task_type, params=params, class_ordering=class_ordering
        )
    if key in {"cnn_1d", "timeseries_cnn"}:
        from ml_engine.models.timeseries.cnn_1d import CNN1DAdapter

        return CNN1DAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key in {"cnn", "neural_network"}:
        from ml_engine.models.vision.cnn import SimpleCNNAdapter

        return SimpleCNNAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "resnet":
        from ml_engine.models.vision.resnet import ResNetAdapter

        return ResNetAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    if key == "efficientnet":
        from ml_engine.models.vision.efficientnet import EfficientNetAdapter

        return EfficientNetAdapter(task_type=task_type, params=params, class_ordering=class_ordering)
    raise ModelAdapterError(f"Unknown model family {model_family!r}; available: {REGISTERED_MODELS}")


def load_torch_adapter_from_artifacts(
    manifest: ModelManifest,
    artifacts_dir: Path,
    artifact_prefix: str,
) -> BaseModelAdapter:
    task_type = TaskType(str(manifest.inference_metadata["task_type"]))
    adapter = create_model_adapter(
        model_family=manifest.model_family,
        task_type=task_type,
        params=manifest.inference_metadata.get("params", {}),
        class_ordering=manifest.class_ordering,
    )
    if not hasattr(adapter, "load_torch_artifacts"):
        raise ModelAdapterError(f"Adapter {manifest.model_family} does not implement load_torch_artifacts")
    adapter.load_torch_artifacts(artifacts_dir, artifact_prefix, manifest.inference_metadata)
    return adapter
