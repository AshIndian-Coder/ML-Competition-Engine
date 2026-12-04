from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.multioutput import MultiOutputClassifier

from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ModelAdapterError, OptionalDependencyError
from ml_engine.models.base import BaseModelAdapter, align_proba_columns, encode_targets


class XGBoostAdapter(BaseModelAdapter):
    model_family = "xgboost"
    model_version = "1.0.0"
    library_name = "xgboost"

    def __init__(
        self,
        task_type: TaskType,
        params: dict[str, Any] | None = None,
        class_ordering: list[str] | None = None,
    ) -> None:
        super().__init__(task_type=task_type, params=params, class_ordering=class_ordering)
        self._estimator: Any = None

    def _import_xgb(self) -> Any:
        try:
            import xgboost as xgb

            return xgb
        except ImportError as exc:
            raise OptionalDependencyError("xgboost is not installed in the current environment") from exc

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> XGBoostAdapter:
        xgb = self._import_xgb()
        x_arr = np.asarray(x_train, dtype=np.float32)
        y_enc = encode_targets(y_train, self.task_type, self.class_ordering)
        common = {
            "n_estimators": int(self.params.get("n_estimators", 150)),
            "max_depth": int(self.params.get("max_depth", 5)),
            "learning_rate": float(self.params.get("learning_rate", 0.05)),
            "subsample": float(self.params.get("subsample", 0.8)),
            "colsample_bytree": float(self.params.get("colsample_bytree", 0.8)),
            "reg_alpha": float(self.params.get("reg_alpha", 0.01)),
            "reg_lambda": float(self.params.get("reg_lambda", 1.0)),
            "n_jobs": int(self.params.get("n_jobs", 2)),
            "random_state": int(self.params.get("random_state", 42)),
            "verbosity": 0,
        }
        if self.task_type == TaskType.REGRESSION:
            self._estimator = xgb.XGBRegressor(**common)
        elif self.task_type == TaskType.MULTILABEL:
            self._estimator = MultiOutputClassifier(xgb.XGBClassifier(**common, eval_metric="logloss"))
        elif self.task_type == TaskType.MULTICLASS:
            self._estimator = xgb.XGBClassifier(
                **common,
                objective="multi:softprob",
                num_class=len(self.class_ordering),
                eval_metric="mlogloss",
            )
        else:
            self._estimator = xgb.XGBClassifier(**common, eval_metric="logloss")
        self._estimator.fit(x_arr, y_enc)
        self.is_fitted = True
        return self

    def predict(self, x_data: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("XGBoostAdapter is not fitted")
        x_arr = np.asarray(x_data, dtype=np.float32)
        if self.task_type == TaskType.REGRESSION:
            return np.asarray(self._estimator.predict(x_arr), dtype=np.float64).reshape(-1)
        if self.task_type == TaskType.MULTILABEL:
            return (self.predict_proba(x_arr) >= 0.5).astype(np.int64)
        probs = self.predict_proba(x_arr)
        indices = np.argmax(probs, axis=1)
        return np.asarray([self.class_ordering[int(i)] for i in indices])

    def predict_proba(self, x_data: np.ndarray) -> np.ndarray:
        if self.task_type == TaskType.REGRESSION:
            raise ModelAdapterError("predict_proba unavailable for regression")
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("XGBoostAdapter is not fitted")
        x_arr = np.asarray(x_data, dtype=np.float32)
        if self.task_type == TaskType.MULTILABEL:
            raw_list = self._estimator.predict_proba(x_arr)
            cols = [
                np.asarray(item, dtype=np.float64)[:, 1]
                if np.asarray(item).shape[1] > 1
                else np.asarray(item, dtype=np.float64)[:, 0]
                for item in raw_list
            ]
            return np.column_stack(cols)
        raw = self._estimator.predict_proba(x_arr)
        learned = [int(c) for c in getattr(self._estimator, "classes_", range(len(self.class_ordering)))]
        return align_proba_columns(raw, learned, len(self.class_ordering))
