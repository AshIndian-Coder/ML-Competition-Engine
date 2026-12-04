from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from ml_engine.core.config import PreprocessingConfig
from ml_engine.core.exceptions import PreprocessingError
from ml_engine.preprocessing.base import BasePreprocessor


class TabularPreprocessor(BasePreprocessor):
    def __init__(
        self,
        config: PreprocessingConfig,
        feature_columns: list[str] | None = None,
    ) -> None:
        super().__init__(config=config)
        self.feature_columns = list(feature_columns) if feature_columns else []
        self.numeric_columns: list[str] = []
        self.categorical_columns: list[str] = []
        self._transformer: ColumnTransformer | None = None

    def _build_numeric_pipeline(self) -> Pipeline:
        imp_strategy = (
            self.config.numeric_imputer if self.config.numeric_imputer in {"mean", "median"} else "median"
        )
        steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy=imp_strategy))]
        if self.config.numeric_scaler == "standard":
            steps.append(("scaler", StandardScaler()))
        elif self.config.numeric_scaler == "robust":
            steps.append(("scaler", RobustScaler()))
        elif self.config.numeric_scaler == "minmax":
            steps.append(("scaler", MinMaxScaler()))
        return Pipeline(steps)

    def _build_categorical_pipeline(self) -> Pipeline:
        steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ]
        if self.config.categorical_encoder == "onehot":
            steps.append(
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                )
            )
        else:
            steps.append(
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-2,
                        dtype=np.float32,
                    ),
                )
            )
        return Pipeline(steps)

    def fit(self, data: pd.DataFrame) -> TabularPreprocessor:
        if not isinstance(data, pd.DataFrame):
            raise PreprocessingError("TabularPreprocessor expects a pandas DataFrame")
        cols = self.feature_columns or list(data.columns)
        missing = [c for c in cols if c not in data.columns]
        if missing:
            raise PreprocessingError(f"Columns missing during TabularPreprocessor.fit: {missing}")
        subset = data[cols].copy()
        self.numeric_columns = [
            c
            for c in cols
            if pd.api.types.is_numeric_dtype(subset[c]) and not pd.api.types.is_bool_dtype(subset[c])
        ]
        self.categorical_columns = [c for c in cols if c not in self.numeric_columns]
        for c in self.categorical_columns:
            subset[c] = subset[c].astype("object").where(subset[c].notna(), np.nan).astype(str)

        transformers: list[tuple[str, object, list[str]]] = []
        if self.numeric_columns:
            transformers.append(("num", self._build_numeric_pipeline(), self.numeric_columns))
        if self.categorical_columns:
            transformers.append(("cat", self._build_categorical_pipeline(), self.categorical_columns))
        if not transformers:
            raise PreprocessingError("No usable feature columns found for TabularPreprocessor")

        self._transformer = ColumnTransformer(transformers=transformers, remainder="drop")
        self._transformer.fit(subset)
        self.fitted_sample_count = len(subset)
        raw_names = [str(name) for name in self._transformer.get_feature_names_out()]
        self.feature_names_out = raw_names
        self.is_fitted = True
        return self

    def transform(self, data: pd.DataFrame, is_train: bool = False) -> np.ndarray:
        if not self.is_fitted or self._transformer is None:
            raise PreprocessingError("TabularPreprocessor must be fitted before transform")
        cols = self.numeric_columns + self.categorical_columns
        subset = data[cols].copy()
        for c in self.categorical_columns:
            subset[c] = subset[c].astype("object").where(subset[c].notna(), np.nan).astype(str)
        transformed = self._transformer.transform(subset)
        arr = np.asarray(transformed, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
