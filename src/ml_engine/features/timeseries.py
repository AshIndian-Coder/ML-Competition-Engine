from __future__ import annotations

import numpy as np
import pandas as pd

from ml_engine.core.config import FeaturesConfig
from ml_engine.features.base import BaseFeatureEngineer
from ml_engine.preprocessing.timeseries import _ensure_3d_signal


class TimeSeriesFeatureExtractor(BaseFeatureEngineer):
    def __init__(self, config: FeaturesConfig) -> None:
        super().__init__()
        self.config = config
        self.n_channels: int = 1

    def fit(self, data: np.ndarray) -> TimeSeriesFeatureExtractor:
        signals = _ensure_3d_signal(data)
        self.n_channels = int(signals.shape[1])
        cols: list[str] = []
        for ch in range(self.n_channels):
            if self.config.enable_timeseries_stats:
                cols.extend(
                    [
                        f"ts_ch{ch}_mean",
                        f"ts_ch{ch}_std",
                        f"ts_ch{ch}_min",
                        f"ts_ch{ch}_max",
                        f"ts_ch{ch}_median",
                        f"ts_ch{ch}_iqr",
                        f"ts_ch{ch}_rms",
                        f"ts_ch{ch}_zcr",
                    ]
                )
            if self.config.enable_timeseries_fft:
                cols.extend(
                    [
                        f"ts_ch{ch}_fft_dom_bin",
                        f"ts_ch{ch}_fft_energy",
                        f"ts_ch{ch}_fft_centroid",
                    ]
                )
        self.generated_columns = cols
        self.is_fitted = True
        return self

    def transform(self, data: np.ndarray) -> pd.DataFrame:
        signals = _ensure_3d_signal(data)
        feature_dict: dict[str, np.ndarray] = {}
        for ch in range(signals.shape[1]):
            x = signals[:, ch, :]
            if self.config.enable_timeseries_stats:
                feature_dict[f"ts_ch{ch}_mean"] = np.mean(x, axis=1)
                feature_dict[f"ts_ch{ch}_std"] = np.std(x, axis=1)
                feature_dict[f"ts_ch{ch}_min"] = np.min(x, axis=1)
                feature_dict[f"ts_ch{ch}_max"] = np.max(x, axis=1)
                feature_dict[f"ts_ch{ch}_median"] = np.median(x, axis=1)
                q75 = np.percentile(x, 75, axis=1)
                q25 = np.percentile(x, 25, axis=1)
                feature_dict[f"ts_ch{ch}_iqr"] = q75 - q25
                feature_dict[f"ts_ch{ch}_rms"] = np.sqrt(np.mean(np.square(x), axis=1))
                signs = np.signbit(x)
                zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1) if x.shape[1] > 1 else np.zeros(len(x))
                feature_dict[f"ts_ch{ch}_zcr"] = zcr
            if self.config.enable_timeseries_fft:
                spectrum = np.abs(np.fft.rfft(x, axis=1))
                mag = spectrum[:, 1:] if spectrum.shape[1] > 1 else spectrum
                dom_bin = np.argmax(mag, axis=1).astype(np.float32)
                energy = np.mean(np.square(mag), axis=1).astype(np.float32)
                freqs = np.arange(1, mag.shape[1] + 1, dtype=np.float32)[np.newaxis, :]
                denom = np.maximum(np.sum(mag, axis=1), 1e-8)
                centroid = (np.sum(mag * freqs, axis=1) / denom).astype(np.float32)
                feature_dict[f"ts_ch{ch}_fft_dom_bin"] = dom_bin
                feature_dict[f"ts_ch{ch}_fft_energy"] = energy
                feature_dict[f"ts_ch{ch}_fft_centroid"] = centroid
        return pd.DataFrame(feature_dict).astype(np.float32)
