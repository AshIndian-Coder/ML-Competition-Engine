from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.multioutput import MultiOutputClassifier

from ml_engine.core.enums import DataModality, TaskType
from ml_engine.core.exceptions import ModelAdapterError
from ml_engine.models.base import BaseModelAdapter, align_proba_columns, encode_targets


class DummyModelAdapter(BaseModelAdapter):
    model_family = "dummy"
    model_version = "1.0.0"
    library_name = "scikit-learn"

    def __init__(
        self,
        task_type: TaskType,
        params: dict[str, Any] | None = None,
        class_ordering: list[str] | None = None,
    ) -> None:
        super().__init__(task_type=task_type, params=params, class_ordering=class_ordering)
        self._estimator: Any = None

    def _flatten_features(self, x_data: Any) -> np.ndarray:
        arr = np.asarray(x_data)
        return arr.reshape(arr.shape[0], -1).astype(np.float32)

    def fit(
        self,
        x_train: Any,
        y_train: np.ndarray,
        x_val: Any | None = None,
        y_val: np.ndarray | None = None,
    ) -> DummyModelAdapter:
        flat_x = self._flatten_features(x_train)
        y_enc = encode_targets(y_train, self.task_type, self.class_ordering)
        if self.task_type == TaskType.REGRESSION:
            strategy = str(self.params.get("strategy", "mean"))
            self._estimator = DummyRegressor(strategy=strategy)
        elif self.task_type == TaskType.MULTILABEL:
            self._estimator = MultiOutputClassifier(DummyClassifier(strategy="prior"))
        else:
            strategy = str(self.params.get("strategy", "prior"))
            self._estimator = DummyClassifier(strategy=strategy)
        self._estimator.fit(flat_x, y_enc)
        self.is_fitted = True
        return self

    def predict(self, x_data: Any) -> np.ndarray:
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("DummyModelAdapter is not fitted")
        flat_x = self._flatten_features(x_data)
        if self.task_type == TaskType.REGRESSION:
            return np.asarray(self._estimator.predict(flat_x), dtype=np.float64).reshape(-1)
        if self.task_type == TaskType.MULTILABEL:
            return (self.predict_proba(x_data) >= 0.5).astype(np.int64)
        probs = self.predict_proba(x_data)
        indices = np.argmax(probs, axis=1)
        return np.asarray([self.class_ordering[int(i)] for i in indices])

    def predict_proba(self, x_data: Any) -> np.ndarray:
        if self.task_type == TaskType.REGRESSION:
            raise ModelAdapterError("predict_proba unavailable for regression")
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("DummyModelAdapter is not fitted")
        flat_x = self._flatten_features(x_data)
        if self.task_type == TaskType.MULTILABEL:
            raw_list = self._estimator.predict_proba(flat_x)
            cols = [
                np.asarray(item, dtype=np.float64)[:, 1]
                if np.asarray(item).shape[1] > 1
                else np.asarray(item, dtype=np.float64)[:, 0]
                for item in raw_list
            ]
            return np.column_stack(cols)
        raw = self._estimator.predict_proba(flat_x)
        learned = [int(c) for c in self._estimator.classes_]
        return align_proba_columns(raw, learned, len(self.class_ordering))


def default_baseline_families(modality: DataModality) -> list[str]:
    if modality == DataModality.TABULAR:
        return ["dummy", "linear"]
    if modality == DataModality.TIMESERIES:
        return ["dummy", "feature_based"]
    return ["dummy", "cnn"]


def run_baseline_experiments(
    trainer: Any,
    run_id: str,
    worker_id: str = "LOCAL_001",
) -> list[str]:
    modality = trainer.engine_config.competition.modality
    families = default_baseline_families(modality)
    completed_ids: list[str] = []
    for family in families:
        exp_manifest = trainer.run_new_experiment(
            run_id=run_id,
            model_family=family,
            model_params={},
            worker_id=worker_id,
        )
        completed_ids.append(exp_manifest.experiment_id)
    return completed_ids
