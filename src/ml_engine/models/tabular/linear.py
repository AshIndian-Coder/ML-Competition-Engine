from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputClassifier

from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ModelAdapterError
from ml_engine.models.base import BaseModelAdapter, align_proba_columns, encode_targets


class LinearModelAdapter(BaseModelAdapter):
    model_family = "linear"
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

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> LinearModelAdapter:
        x_arr = np.asarray(x_train, dtype=np.float64)
        y_enc = encode_targets(y_train, self.task_type, self.class_ordering)
        c_val = float(self.params.get("C", 1.0))
        alpha_val = float(self.params.get("alpha", 1.0))
        seed = int(self.params.get("random_state", 42))
        max_iter = int(self.params.get("max_iter", 500))

        if self.task_type == TaskType.REGRESSION:
            self._estimator = Ridge(alpha=alpha_val, random_state=seed)
        elif self.task_type == TaskType.MULTILABEL:
            base = LogisticRegression(C=c_val, max_iter=max_iter, random_state=seed)
            self._estimator = MultiOutputClassifier(base)
        else:
            self._estimator = LogisticRegression(C=c_val, max_iter=max_iter, random_state=seed)

        self._estimator.fit(x_arr, y_enc)
        self.is_fitted = True
        return self

    def predict(self, x_data: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("LinearModelAdapter is not fitted")
        x_arr = np.asarray(x_data, dtype=np.float64)
        if self.task_type == TaskType.REGRESSION:
            return np.asarray(self._estimator.predict(x_arr), dtype=np.float64).reshape(-1)
        if self.task_type == TaskType.MULTILABEL:
            probs = self.predict_proba(x_arr)
            return (probs >= 0.5).astype(np.int64)
        probs = self.predict_proba(x_arr)
        indices = np.argmax(probs, axis=1)
        return np.asarray([self.class_ordering[int(i)] for i in indices])

    def predict_proba(self, x_data: np.ndarray) -> np.ndarray:
        if self.task_type == TaskType.REGRESSION:
            raise ModelAdapterError("predict_proba unavailable for regression")
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("LinearModelAdapter is not fitted")
        x_arr = np.asarray(x_data, dtype=np.float64)
        if self.task_type == TaskType.MULTILABEL:
            raw_list = self._estimator.predict_proba(x_arr)
            cols = []
            for item in raw_list:
                arr = np.asarray(item, dtype=np.float64)
                cols.append(arr[:, 1] if arr.shape[1] > 1 else arr[:, 0])
            return np.column_stack(cols)
        raw = self._estimator.predict_proba(x_arr)
        learned = [int(c) for c in self._estimator.classes_]
        return align_proba_columns(raw, learned, len(self.class_ordering))
