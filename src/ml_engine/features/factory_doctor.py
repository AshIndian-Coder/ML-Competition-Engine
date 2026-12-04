from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, hilbert, sosfiltfilt

from ml_engine.features.base import BaseFeatureEngineer


class FactoryDoctorFeatureExtractor(BaseFeatureEngineer):
    """Physics-informed features for the Factory Doctor vibration challenge."""

    sampling_rate_hz = 2048.0
    harmonic_orders = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    numerical_metadata_columns = ("rpm", "load_pct", "power_kw", "age_years", "temperature_c")
    categorical_metadata_columns = ("machine_type", "bearing_model", "sensor_mount")
    bearing_order_columns = ("bpfo_order", "bpfi_order", "bsf_order", "ftf_order")

    def __init__(self, batch_size: int = 512) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.category_levels: dict[str, list[str]] = {}
        self.bearing_orders: pd.DataFrame | None = None
        self._sos = butter(4, [400, 1000], btype="bandpass", fs=self.sampling_rate_hz, output="sos")

    def fit(
        self,
        signals: np.ndarray,
        metadata: pd.DataFrame | None = None,
        bearing_reference: pd.DataFrame | None = None,
    ) -> FactoryDoctorFeatureExtractor:
        metadata = self._require_metadata(metadata, len(signals))
        self.bearing_orders = self._normalise_bearing_reference(bearing_reference)
        self.category_levels = {
            column: sorted(metadata[column].astype(str).unique().tolist())
            for column in self.categorical_metadata_columns
        }
        self.generated_columns = self._feature_names()
        self.is_fitted = True
        return self

    def transform(
        self,
        signals: np.ndarray,
        metadata: pd.DataFrame | None = None,
        bearing_reference: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if not self.is_fitted or self.bearing_orders is None:
            raise ValueError("FactoryDoctorFeatureExtractor must be fitted before transform")
        metadata = self._require_metadata(metadata, len(signals))
        if bearing_reference is not None:
            reference = self._normalise_bearing_reference(bearing_reference)
        else:
            reference = self.bearing_orders
        numeric_features = self._signal_features(np.asarray(signals), metadata, reference)
        metadata_features = self._metadata_features(metadata)
        result = np.column_stack([numeric_features, metadata_features])
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return pd.DataFrame(result, columns=self.generated_columns)

    def fit_transform(
        self,
        signals: np.ndarray,
        metadata: pd.DataFrame | None = None,
        bearing_reference: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        return self.fit(signals, metadata, bearing_reference).transform(signals, metadata)

    @classmethod
    def _require_metadata(cls, metadata: pd.DataFrame | None, expected_rows: int) -> pd.DataFrame:
        if metadata is None:
            raise ValueError("Factory Doctor features require machine metadata")
        missing = [
            column
            for column in (*cls.numerical_metadata_columns, *cls.categorical_metadata_columns)
            if column not in metadata.columns
        ]
        if missing:
            raise ValueError(f"Factory Doctor metadata columns missing: {missing}")
        if len(metadata) != expected_rows:
            raise ValueError("Signal and metadata row counts must match")
        return metadata.reset_index(drop=True)

    @classmethod
    def _normalise_bearing_reference(cls, bearing_reference: pd.DataFrame | None) -> pd.DataFrame:
        if bearing_reference is None:
            raise ValueError("Factory Doctor features require the bearings auxiliary table")
        required = ("bearing_model", *cls.bearing_order_columns)
        missing = [column for column in required if column not in bearing_reference.columns]
        if missing:
            raise ValueError(f"Bearing reference columns missing: {missing}")
        normalised = bearing_reference.loc[:, required].copy()
        normalised["bearing_model"] = normalised["bearing_model"].astype(str)
        normalised = normalised.set_index("bearing_model")
        if normalised.index.has_duplicates:
            raise ValueError("Bearing reference has duplicate bearing_model values")
        return normalised.astype(np.float32)

    @staticmethod
    def _peak_at(spectrum: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
        bins = np.rint(frequencies).astype(np.int32)
        offsets = np.arange(-2, 3, dtype=np.int32)
        indices = np.clip(bins[..., np.newaxis] + offsets, 1, spectrum.shape[1] - 1)
        rows = np.arange(spectrum.shape[0])[:, np.newaxis, np.newaxis]
        return spectrum[rows, indices].max(axis=2)

    def _bearing_orders_for(self, metadata: pd.DataFrame, reference: pd.DataFrame) -> np.ndarray:
        models = metadata["bearing_model"].astype(str)
        missing = sorted(set(models) - set(reference.index.astype(str)))
        if missing:
            raise ValueError(f"Bearing models missing from reference: {missing}")
        orders = reference.loc[models, list(self.bearing_order_columns)].to_numpy(dtype=np.float32)
        orders[:, 2] *= 2.0  # Ball faults occur at twice the quoted BSF order.
        return orders

    def _signal_features(
        self,
        signals: np.ndarray,
        metadata: pd.DataFrame,
        bearing_reference: pd.DataFrame,
    ) -> np.ndarray:
        if signals.ndim != 2:
            raise ValueError(f"Factory Doctor signals must have shape (samples, timesteps), got {signals.shape}")
        if signals.shape[1] != int(self.sampling_rate_hz):
            raise ValueError("Factory Doctor expects one-second signals sampled at 2,048 Hz")
        all_features: list[np.ndarray] = []
        all_bearing_orders = self._bearing_orders_for(metadata, bearing_reference)

        for start in range(0, len(signals), self.batch_size):
            stop = min(start + self.batch_size, len(signals))
            x = np.asarray(signals[start:stop], dtype=np.float32)
            x = x - x.mean(axis=1, keepdims=True)
            spectrum = np.abs(np.fft.rfft(x, axis=1))
            power = spectrum**2
            rpm_hz = metadata["rpm"].iloc[start:stop].to_numpy(dtype=np.float32)[:, np.newaxis] / 60.0
            harmonic_amp = self._peak_at(spectrum, rpm_hz * self.harmonic_orders[np.newaxis, :])
            spectrum_base = np.median(spectrum[:, 5:400], axis=1, keepdims=True) + 1e-6

            filtered = sosfiltfilt(self._sos, x, axis=1)
            envelope = np.abs(hilbert(filtered, axis=1))
            envelope_spectrum = np.abs(np.fft.rfft(envelope - envelope.mean(axis=1, keepdims=True), axis=1))
            bearing_amp = self._peak_at(envelope_spectrum, rpm_hz * all_bearing_orders[start:stop])
            envelope_base = np.median(envelope_spectrum[:, 2:300], axis=1, keepdims=True) + 1e-6

            crest = np.abs(x).max(axis=1) / np.maximum(x.std(axis=1), 1e-6)
            filtered_crest = np.abs(filtered).max(axis=1) / np.maximum(filtered.std(axis=1), 1e-6)
            columns: list[np.ndarray] = [
                x.std(axis=1),
                np.abs(x).max(axis=1),
                crest,
                stats.kurtosis(x, axis=1),
                stats.skew(x, axis=1),
                np.percentile(x, 1, axis=1),
                np.percentile(x, 99, axis=1),
            ]
            columns.extend(np.log1p(power[:, low:high].sum(axis=1)) for low, high in self._bands())
            columns.extend(
                [
                    stats.kurtosis(filtered, axis=1),
                    filtered_crest,
                    stats.kurtosis(envelope, axis=1),
                    np.log1p(bearing_amp),
                    np.log1p(bearing_amp / envelope_base),
                    np.log1p(harmonic_amp),
                    np.log1p(harmonic_amp / spectrum_base),
                    np.log1p(harmonic_amp[:, 1:2] / (harmonic_amp[:, 3:4] + 1e-6)),
                    np.log1p(harmonic_amp[:, 3:4] / (harmonic_amp[:, 1:2] + 1e-6)),
                    np.log1p(harmonic_amp[:, 5:].sum(axis=1, keepdims=True) / (harmonic_amp[:, 1:2] + 1e-6)),
                ]
            )

            # --- Tier 1a physics upgrades (all per-signal, fold-local) --------
            power_total = power[:, 1:].sum(axis=1) + 1e-6
            spectral_kurtosis = stats.kurtosis(power, axis=1)
            spectral_crest = spectrum.max(axis=1) / (spectrum.mean(axis=1) + 1e-6)
            spectral_prob = power / power_total[:, np.newaxis]
            spectral_entropy = -(spectral_prob * np.log(spectral_prob + 1e-12)).sum(axis=1)
            spectral_flatness = np.exp(np.log(power + 1e-12).mean(axis=1)) / (power.mean(axis=1) + 1e-6)
            hf_energy_ratio = power[:, 1000:1025].sum(axis=1) / power_total

            cepstrum = np.abs(np.fft.irfft(np.log(power + 1e-6), axis=1))
            cepstral_band = cepstrum[:, 3:300]
            cepstral_peak = cepstral_band.max(axis=1)
            cepstral_peak_ratio = cepstral_peak / (np.median(cepstral_band, axis=1) + 1e-6)

            envelope_modulation = envelope.std(axis=1) / (envelope.mean(axis=1) + 1e-6)

            period = np.clip(np.rint(self.sampling_rate_hz / rpm_hz[:, 0]).astype(np.int32), 2, 1023)
            column_index = np.arange(x.shape[1], dtype=np.int32)[np.newaxis, :]
            shift_index = (column_index - period[:, np.newaxis]) % x.shape[1]
            shifted = np.take_along_axis(x, shift_index, axis=1)
            autocorr_1x = (x * shifted).mean(axis=1) / (x.var(axis=1) + 1e-6)

            sideband_offsets = np.array([[-1.0, 1.0]])
            bpfo_sideband = self._peak_at(
                envelope_spectrum,
                rpm_hz * (all_bearing_orders[start:stop, 0:1] + sideband_offsets),
            ).sum(axis=1)
            bpfi_sideband = self._peak_at(
                envelope_spectrum,
                rpm_hz * (all_bearing_orders[start:stop, 1:2] + sideband_offsets),
            ).sum(axis=1)

            columns.extend(
                [
                    spectral_kurtosis,
                    spectral_crest,
                    spectral_entropy,
                    spectral_flatness,
                    hf_energy_ratio,
                    cepstral_peak,
                    cepstral_peak_ratio,
                    envelope_modulation,
                    autocorr_1x,
                    np.log1p(bpfo_sideband / (bearing_amp[:, 0] + 1e-6)),
                    np.log1p(bpfi_sideband / (bearing_amp[:, 1] + 1e-6)),
                ]
            )
            all_features.append(np.column_stack(columns).astype(np.float32))
        return np.vstack(all_features)

    def _metadata_features(self, metadata: pd.DataFrame) -> np.ndarray:
        numeric = metadata.loc[:, self.numerical_metadata_columns].to_numpy(dtype=np.float32)
        categorical: list[np.ndarray] = []
        for column in self.categorical_metadata_columns:
            values = metadata[column].astype(str).to_numpy()
            for level in self.category_levels[column]:
                categorical.append((values == level).astype(np.float32))
        return np.column_stack([numeric, *categorical])

    @classmethod
    def _bands(cls) -> tuple[tuple[int, int], ...]:
        return ((0, 50), (50, 100), (100, 200), (200, 400), (400, 1025))

    def _feature_names(self) -> list[str]:
        names = ["rms", "peak", "crest", "kurtosis", "skew", "p01", "p99"]
        names.extend(f"fft_power_{low}_{high}" for low, high in self._bands())
        names.extend(["filtered_kurtosis", "filtered_crest", "envelope_kurtosis"])
        names.extend(f"envelope_{name}_log_amp" for name in ("bpfo", "bpfi", "2bsf", "ftf"))
        names.extend(f"envelope_{name}_rel_amp" for name in ("bpfo", "bpfi", "2bsf", "ftf"))
        names.extend(f"order_{order:g}_log_amp" for order in self.harmonic_orders)
        names.extend(f"order_{order:g}_rel_amp" for order in self.harmonic_orders)
        names.extend(["order_1_to_2", "order_2_to_1", "high_harmonics_to_1"])
        names.extend(
            [
                "spectral_kurtosis",
                "spectral_crest",
                "spectral_entropy",
                "spectral_flatness",
                "hf_energy_ratio",
                "cepstral_peak",
                "cepstral_peak_ratio",
                "envelope_modulation",
                "autocorr_1x",
                "envelope_bpfo_sideband_rel",
                "envelope_bpfi_sideband_rel",
            ]
        )
        names.extend(self.numerical_metadata_columns)
        for column in self.categorical_metadata_columns:
            names.extend(f"{column}_{level}" for level in self.category_levels[column])
        return names
