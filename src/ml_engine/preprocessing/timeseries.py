from __future__ import annotations

import numpy as np

from ml_engine.core.config import PreprocessingConfig
from ml_engine.core.exceptions import PreprocessingError
from ml_engine.preprocessing.base import BasePreprocessor


def _ensure_3d_signal(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        return arr[:, np.newaxis, :]
    if arr.ndim == 3:
        return arr
    raise PreprocessingError(f"TimeSeriesPreprocessor expects 2D or 3D array, got shape {arr.shape}")


class TimeSeriesPreprocessor(BasePreprocessor):
    def __init__(self, config: PreprocessingConfig) -> None:
        super().__init__(config=config)
        self.channel_mean: np.ndarray | None = None
        self.channel_std: np.ndarray | None = None
        self.target_length: int = 0

    def fit(self, data: np.ndarray) -> TimeSeriesPreprocessor:
        signals = _ensure_3d_signal(data)
        self.channel_mean = signals.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        std = signals.std(axis=(0, 2), keepdims=True).astype(np.float32)
        self.channel_std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        self.target_length = int(signals.shape[2])
        self.fitted_sample_count = int(signals.shape[0])
        self.feature_names_out = [f"ch_{i}" for i in range(signals.shape[1])]
        self.is_fitted = True
        return self

    def transform(self, data: np.ndarray, is_train: bool = False) -> np.ndarray:
        if not self.is_fitted or self.channel_mean is None or self.channel_std is None:
            raise PreprocessingError("TimeSeriesPreprocessor must be fitted before transform")
        signals = _ensure_3d_signal(data)
        cur_len = signals.shape[2]
        if cur_len > self.target_length:
            signals = signals[:, :, : self.target_length]
        elif cur_len < self.target_length:
            pad_width = ((0, 0), (0, 0), (0, self.target_length - cur_len))
            signals = np.pad(signals, pad_width, mode="constant", constant_values=0.0)
        normalized = (signals - self.channel_mean) / self.channel_std
        return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
