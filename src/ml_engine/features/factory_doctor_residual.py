"""Machine-conditional healthy-residual features for Factory Doctor.

Global feature thresholds cannot express "2X is unusually large *for this
pump, at this RPM and load*".  This transformer learns what healthy looks
like per machine context and converts every numeric feature into a z-scored
residual against that expectation.

Protocol
--------
* ``fit`` sees only the outer training fold's healthy rows.  Validation and
  test rows are never used to estimate means, scales, or regressions.
* Context = (machine_type, bearing_model, sensor_mount).  Within each context
  a small ridge regression on standardized numeric metadata predicts every
  feature for healthy machines; contexts with too few healthy rows fall back
  to a global healthy model.
* ``transform`` returns clipped z-residuals for every row, healthy or not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NUMERIC_METADATA = ("rpm", "load_pct", "power_kw", "age_years", "temperature_c")
CONTEXT_COLUMNS = ("machine_type", "bearing_model", "sensor_mount")


@dataclass
class _GroupModel:
    beta: np.ndarray  # (design_dim, n_features)
    scale: np.ndarray  # (n_features,)


class HealthyResidualizer:
    def __init__(self, min_group_rows: int = 150, ridge: float = 10.0, clip: float = 10.0):
        self.min_group_rows = int(min_group_rows)
        self.ridge = float(ridge)
        self.clip = float(clip)
        self.feature_names_: list[str] = []
        self.meta_mean_: np.ndarray | None = None
        self.meta_std_: np.ndarray | None = None
        self.global_model_: _GroupModel | None = None
        self.group_models_: dict[str, _GroupModel] = {}

    @staticmethod
    def _design(metadata: pd.DataFrame, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        numeric = metadata.loc[:, NUMERIC_METADATA].to_numpy(dtype=np.float64)
        numeric = (numeric - mean) / std
        return np.column_stack([np.ones(len(metadata)), numeric])

    def _fit_group(self, design: np.ndarray, values: np.ndarray) -> _GroupModel:
        # Ridge on all coefficients except the intercept.
        penalty = np.eye(design.shape[1]) * self.ridge
        penalty[0, 0] = 1e-8
        gram = design.T @ design + penalty
        beta = np.linalg.solve(gram, design.T @ values)
        residual = values - design @ beta
        scale = residual.std(axis=0)
        return _GroupModel(beta=beta, scale=scale)

    def fit(
        self,
        features: pd.DataFrame,
        metadata: pd.DataFrame,
        healthy_mask: np.ndarray,
    ) -> "HealthyResidualizer":
        numeric = features.select_dtypes(include=[np.number])
        numeric = numeric.loc[:, numeric.std(axis=0) > 1e-10]
        self.feature_names_ = list(numeric.columns)
        values = np.nan_to_num(
            numeric.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        healthy_mask = np.asarray(healthy_mask, dtype=bool)
        if healthy_mask.sum() < 50:
            raise ValueError("Not enough healthy rows to fit the residualizer")

        meta_numeric = metadata.loc[:, NUMERIC_METADATA].to_numpy(dtype=np.float64)
        self.meta_mean_ = meta_numeric[healthy_mask].mean(axis=0)
        std = meta_numeric[healthy_mask].std(axis=0)
        self.meta_std_ = np.where(std < 1e-8, 1.0, std)

        design = self._design(metadata, self.meta_mean_, self.meta_std_)
        global_scale_floor = values[healthy_mask].std(axis=0)
        global_scale_floor = np.where(global_scale_floor < 1e-8, 1e-8, global_scale_floor)
        self.global_model_ = self._fit_group(design[healthy_mask], values[healthy_mask])
        self.global_model_.scale = np.maximum(
            self.global_model_.scale, 0.05 * global_scale_floor
        )
        self._scale_floor = 0.05 * global_scale_floor

        contexts = (
            metadata.loc[:, CONTEXT_COLUMNS].astype(str).agg("|".join, axis=1).to_numpy()
        )
        self.group_models_ = {}
        for context in pd.unique(contexts[healthy_mask]):
            rows = healthy_mask & (contexts == context)
            if rows.sum() < self.min_group_rows:
                continue
            model = self._fit_group(design[rows], values[rows])
            model.scale = np.maximum(model.scale, self._scale_floor)
            self.group_models_[context] = model
        return self

    def transform(self, features: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
        if self.global_model_ is None:
            raise RuntimeError("Residualizer is not fitted")
        values = np.nan_to_num(
            features.loc[:, self.feature_names_].to_numpy(dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        design = self._design(metadata, self.meta_mean_, self.meta_std_)
        contexts = (
            metadata.loc[:, CONTEXT_COLUMNS].astype(str).agg("|".join, axis=1).to_numpy()
        )

        expected = design @ self.global_model_.beta
        scale = np.broadcast_to(self.global_model_.scale, values.shape).copy()
        for context, model in self.group_models_.items():
            rows = contexts == context
            if not rows.any():
                continue
            expected[rows] = design[rows] @ model.beta
            scale[rows] = model.scale

        z = (values - expected) / np.where(scale < 1e-8, 1e-8, scale)
        z = np.clip(z, -self.clip, self.clip)
        return pd.DataFrame(z, columns=[f"res_{name}" for name in self.feature_names_])
