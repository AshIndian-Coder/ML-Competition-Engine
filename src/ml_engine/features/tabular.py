from __future__ import annotations

import numpy as np
import pandas as pd

from ml_engine.core.config import FeaturesConfig
from ml_engine.features.base import BaseFeatureEngineer


class TabularFeatureEngineer(BaseFeatureEngineer):
    def __init__(self, config: FeaturesConfig, feature_columns: list[str]) -> None:
        super().__init__()
        self.config = config
        self.feature_columns = list(feature_columns)
        self.numeric_columns: list[str] = []
        self.interaction_pairs: list[tuple[str, str]] = []

    def fit(self, data: pd.DataFrame) -> TabularFeatureEngineer:
        subset = data[self.feature_columns]
        self.numeric_columns = [
            c
            for c in self.feature_columns
            if pd.api.types.is_numeric_dtype(subset[c]) and not pd.api.types.is_bool_dtype(subset[c])
        ]
        self.interaction_pairs = []
        if self.config.enable_tabular_interactions and len(self.numeric_columns) >= 2:
            variances = subset[self.numeric_columns].var(ddof=0).fillna(0.0)
            top_cols = [str(c) for c in variances.sort_values(ascending=False).head(3).index.tolist()]
            for idx in range(len(top_cols)):
                for jdx in range(idx + 1, len(top_cols)):
                    self.interaction_pairs.append((top_cols[idx], top_cols[jdx]))

        generated: list[str] = []
        if self.config.enable_missing_indicators:
            generated.append("__row_missing_count")
        if len(self.numeric_columns) >= 2:
            generated.extend(["__num_row_mean", "__num_row_std"])
        for left, right in self.interaction_pairs:
            generated.append(f"__prod_{left}__{right}")
            generated.append(f"__diff_{left}__{right}")
        self.generated_columns = generated
        self.is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data[self.feature_columns].copy()
        if self.config.enable_missing_indicators:
            out["__row_missing_count"] = out.isna().sum(axis=1).astype(np.float32)
        if len(self.numeric_columns) >= 2:
            num_vals = out[self.numeric_columns].astype(float)
            out["__num_row_mean"] = num_vals.mean(axis=1).fillna(0.0).astype(np.float32)
            out["__num_row_std"] = num_vals.std(axis=1, ddof=0).fillna(0.0).astype(np.float32)
        for left, right in self.interaction_pairs:
            lval = out[left].astype(float).fillna(0.0)
            rval = out[right].astype(float).fillna(0.0)
            out[f"__prod_{left}__{right}"] = (lval * rval).astype(np.float32)
            out[f"__diff_{left}__{right}"] = (lval - rval).astype(np.float32)
        return out
