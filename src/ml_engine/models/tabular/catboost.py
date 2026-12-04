from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.multioutput import MultiOutputClassifier

from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ModelAdapterError, OptionalDependencyError
from ml_engine.models.base import BaseModelAdapter, align_proba_columns, encode_targets


class CatBoostAdapter(BaseModelAdapter):
    model_family = "catboost"
    model_version = "1.0.0"
    library_name = "catboost"

    def __init__(
        self,
        task_type: TaskType,
        params: dict[str, Any] | None = None,
        class_ordering: list[str] | None = None,
    ) -> None:
        super().__init__(task_type=task_type, params=params, class_ordering=class_ordering)
        self._estimator: Any = None

    def _import_cb(self) -> Any:
        try:
            import catboost as cb

            return cb
        except ImportError as exc:
            raise OptionalDependencyError("catboost is not installed in the current environment") from exc

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> CatBoostAdapter:
        cb = self._import_cb()
        x_arr = np.asarray(x_train, dtype=np.float32)
        y_enc = encode_targets(y_train, self.task_type, self.class_ordering)
        common = {
            "iterations": int(self.params.get("iterations", 600)),
            "depth": int(self.params.get("depth", 5)),
            "learning_rate": float(self.params.get("learning_rate", 0.05)),
            "l2_leaf_reg": float(self.params.get("l2_leaf_reg", 3.0)),
            "random_seed": int(self.params.get("random_seed", self.params.get("random_state", 42))),
            "verbose": self.params.get("verbose", False),
            "allow_writing_files": bool(self.params.get("allow_writing_files", False)),
            "thread_count": int(self.params.get("thread_count", 2)),
        }
        if self.task_type == TaskType.MULTICLASS:
            common["loss_function"] = str(self.params.get("loss_function", "MultiClass"))
            common["eval_metric"] = str(self.params.get("eval_metric", "TotalF1:average=Macro"))
        if "class_weights" in self.params:
            common["class_weights"] = self.params["class_weights"]
        if bool(self.params.get("save_snapshot", False)):
            snapshot_file = Path(str(self.params["snapshot_file"]))
            snapshot_file.parent.mkdir(parents=True, exist_ok=True)
            common["save_snapshot"] = True
            common["snapshot_file"] = str(snapshot_file)
            common["snapshot_interval"] = int(self.params.get("snapshot_interval", 60))
            common["allow_writing_files"] = True
        if self.task_type == TaskType.REGRESSION:
            self._estimator = cb.CatBoostRegressor(**common)
        elif self.task_type == TaskType.MULTILABEL:
            self._estimator = MultiOutputClassifier(cb.CatBoostClassifier(**common))
        else:
            self._estimator = cb.CatBoostClassifier(**common)
        fit_kwargs: dict[str, Any] = {}
        if x_val is not None and y_val is not None and self.task_type != TaskType.MULTILABEL:
            y_val_enc = encode_targets(y_val, self.task_type, self.class_ordering)
            fit_kwargs["eval_set"] = (np.asarray(x_val, dtype=np.float32), y_val_enc)
            fit_kwargs["use_best_model"] = bool(self.params.get("use_best_model", True))
            early_stopping_rounds = self.params.get("early_stopping_rounds")
            if early_stopping_rounds is not None:
                fit_kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
        self._estimator.fit(x_arr, y_enc, **fit_kwargs)
        self.is_fitted = True
        return self

    def predict(self, x_data: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._estimator is None:
            raise ModelAdapterError("CatBoostAdapter is not fitted")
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
            raise ModelAdapterError("CatBoostAdapter is not fitted")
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
        learned = [int(c) for c in self._estimator.classes_]
        return align_proba_columns(raw, learned, len(self.class_ordering))
