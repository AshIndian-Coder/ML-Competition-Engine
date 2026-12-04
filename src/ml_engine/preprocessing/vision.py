from __future__ import annotations

import numpy as np

from ml_engine.core.config import PreprocessingConfig
from ml_engine.core.exceptions import PreprocessingError
from ml_engine.preprocessing.base import BasePreprocessor


def _ensure_4d_images(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, np.newaxis, :, :]
    if arr.ndim != 4:
        raise PreprocessingError(f"VisionPreprocessor expects 3D or 4D tensor, got shape {arr.shape}")
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


class VisionPreprocessor(BasePreprocessor):
    def __init__(self, config: PreprocessingConfig) -> None:
        super().__init__(config=config)
        self.channel_mean: np.ndarray | None = None
        self.channel_std: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> VisionPreprocessor:
        imgs = _ensure_4d_images(data)
        self.channel_mean = imgs.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        std = imgs.std(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        self.channel_std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        self.fitted_sample_count = int(imgs.shape[0])
        self.feature_names_out = [f"channel_{i}" for i in range(imgs.shape[1])]
        self.is_fitted = True
        return self

    def transform(self, data: np.ndarray, is_train: bool = False) -> np.ndarray:
        if not self.is_fitted or self.channel_mean is None or self.channel_std is None:
            raise PreprocessingError("VisionPreprocessor must be fitted before transform")
        imgs = _ensure_4d_images(data)
        normed = (imgs - self.channel_mean) / self.channel_std
        if is_train and self.config.augment_train:
            rng = np.random.default_rng(42)
            flip_mask = rng.random(normed.shape[0]) < 0.5
            normed = normed.copy()
            normed[flip_mask] = normed[flip_mask, :, :, ::-1]
        return normed.astype(np.float32)
