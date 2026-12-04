from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputClassifier

from ml_engine.core.config import FeaturesConfig
from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ModelAdapterError
from ml_engine.features.timeseries import TimeSeriesFeatureExtractor
from ml_engine.models.base import BaseModelAdapter, align_proba_columns, encode_targets


class TimeSeriesFeatureModelAdapter(BaseModelAdapter):
    model_family = "feature_based"
    model_version = "1.0.0"
    library_name = "scikit-learn"

    def __init__(
        self,
        task_type: TaskType,
        params: dict[str, Any] | None = None,
        class_ordering: list[str] | None = None,
    ) -> None:
        super().__init__(task_type=task_type, params=params, class_ordering=class_ordering)
        self._extractor = TimeSeriesFeatureExtractor(FeaturesConfig())
        self._estimator: Any = None

    def _prepare_features(self, x_data: np.ndarray, fit_extractor: bool) -> np.ndarray:
        arr = np.asarray(x_data, dtype=np.float32)
        if arr.ndim == 2:
            return arr
        if fit_extractor:
            feat_df = self._extractor.fit_transform(arr)
            self.feature_names = list(feat_df.columns)
        else:
            feat_df = self._extractor.transform(arr)
        return feat_df.to_numpy(dtype=np.float32)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> TimeSeriesFeatureModelAdapter:
        feats = self._prepare_features(x_train, fit_extractor=True)
        y_enc = encode_targets(y_train, self.task_type, self.class_ordering)
        max_iter = int(self.params.get("max_iter", 120))
        lr = float(self.params.get("learning_rate", 0.05))
        seed = int(self.params.get("random_state", 42))
        if self.task_type == TaskType.REGRESSION:
            self._estimator = HistGradientBoostingRegressor(
                max_iter=max_iter, learning_rate=lr, random_state=seed
            )
        elif self.task_type == TaskType.MULTILABEL:
            self._estimator = MultiOutputClassifier(
                HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=lr, random_state=seed)
            )
        else:
            self._estimator = HistGradientBoostingClassifier(
                max_iter=max_iter, learning_rate=lr, random_state=seed
            )
        self._estimator.fit(feats, y_enc)
        self.is_fitted = True
        return self

    def predict(self, x_data: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("TimeSeriesFeatureModelAdapter is not fitted")
        feats = self._prepare_features(x_data, fit_extractor=False)
        if self.task_type == TaskType.REGRESSION:
            return np.asarray(self._estimator.predict(feats), dtype=np.float64).reshape(-1)
        if self.task_type == TaskType.MULTILABEL:
            return (self.predict_proba(x_data) >= 0.5).astype(np.int64)
        probs = self.predict_proba(x_data)
        indices = np.argmax(probs, axis=1)
        return np.asarray([self.class_ordering[int(i)] for i in indices])

    def predict_proba(self, x_data: np.ndarray) -> np.ndarray:
        if self.task_type == TaskType.REGRESSION:
            raise ModelAdapterError("predict_proba unavailable for regression")
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("TimeSeriesFeatureModelAdapter is not fitted")
        feats = self._prepare_features(x_data, fit_extractor=False)
        if self.task_type == TaskType.MULTILABEL:
            raw_list = self._estimator.predict_proba(feats)
            cols = [
                np.asarray(item, dtype=np.float64)[:, 1]
                if np.asarray(item).shape[1] > 1
                else np.asarray(item, dtype=np.float64)[:, 0]
                for item in raw_list
            ]
            return np.column_stack(cols)
        raw = self._estimator.predict_proba(feats)
        learned = [int(c) for c in self._estimator.classes_]
        return align_proba_columns(raw, learned, len(self.class_ordering))
