"""Physics-first v3 features for the Factory Doctor vibration challenge.

Why v3 exists
-------------
The v2 features sample the FFT at integer bins near ``order * rpm / 60`` and
take a max over +/-2 bins.  That is fragile because:

* the tachometer rpm is only accurate to about +/-0.5%, so at 10X the peak can
  be several bins away from where v2 looks;
* the 50/100 Hz electrical hum lands exactly on 1X/2X for common motor speeds;
* a fixed 400-1000 Hz envelope band misses bearings whose resonance sits
  elsewhere;
* all phase information is discarded.

v3 fixes those four things with a per-row, leakage-free pipeline:

1. refine the shaft frequency with a harmonic-comb search around the reported
   rpm (uses only that row's spectrum);
2. fit cos/sin pairs at every half-order with least squares, so amplitude and
   phase are estimated jointly instead of read off one FFT bin;
3. fit the 50/100/150/200 Hz hum explicitly and expose its amplitude, phase and
   proximity flags, without subtracting it (subtraction would erase a true 2X
   when the machine runs at 3000 rpm);
4. compute the envelope spectrum with zero-padding and pick the best of three
   resonance bands per row, then measure bearing orders and sidebands.

Every feature is computed from a single row plus that row's metadata.  Nothing
is fitted across rows, so the extractor cannot leak validation or test
information into training.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, hilbert, sosfiltfilt

from ml_engine.features.base import BaseFeatureEngineer


class FactoryDoctorV3FeatureExtractor(BaseFeatureEngineer):
    """Order-tracked harmonic + envelope features (per-row, leak-free)."""

    sampling_rate_hz = 2048.0
    harmonic_orders = np.array(
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        dtype=np.float64,
    )
    hum_frequencies_hz = np.array([50.0, 100.0, 150.0, 200.0], dtype=np.float64)
    envelope_bands = ((300.0, 600.0), (450.0, 800.0), (600.0, 1000.0))
    envelope_nfft = 8192
    numerical_metadata_columns = ("rpm", "load_pct", "power_kw", "age_years", "temperature_c")
    categorical_metadata_columns = ("machine_type", "bearing_model", "sensor_mount")
    bearing_order_columns = ("bpfo_order", "bpfi_order", "bsf_order", "ftf_order")

    def __init__(self, batch_size: int = 256, ridge: float = 1e-3, refine_search: float = 0.005) -> None:
        super().__init__()
        self.batch_size = int(batch_size)
        self.ridge = float(ridge)
        self.refine_search = float(refine_search)
        self.category_levels: dict[str, list[str]] = {}
        self.bearing_orders: pd.DataFrame | None = None
        self._sos_bands = [
            butter(4, [low, high], btype="bandpass", fs=self.sampling_rate_hz, output="sos")
            for low, high in self.envelope_bands
        ]

    # ------------------------------------------------------------------
    # fit / transform
    # ------------------------------------------------------------------
    def fit(
        self,
        signals: np.ndarray,
        metadata: pd.DataFrame | None = None,
        bearing_reference: pd.DataFrame | None = None,
    ) -> FactoryDoctorV3FeatureExtractor:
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
            raise ValueError("FactoryDoctorV3FeatureExtractor must be fitted before transform")
        metadata = self._require_metadata(metadata, len(signals))
        reference = (
            self._normalise_bearing_reference(bearing_reference)
            if bearing_reference is not None
            else self.bearing_orders
        )
        signals = np.asarray(signals)
        if signals.ndim != 2 or signals.shape[1] != int(self.sampling_rate_hz):
            raise ValueError("FactoryDoctorV3 expects one-second 2048-sample signals")

        frames: list[pd.DataFrame] = []
        for start in range(0, len(signals), self.batch_size):
            stop = min(start + self.batch_size, len(signals))
            chunk = np.asarray(signals[start:stop], dtype=np.float32)
            meta = metadata.iloc[start:stop].reset_index(drop=True)
            numeric = self._chunk_features(chunk, meta, reference)
            frame = pd.DataFrame(numeric, columns=self._numeric_feature_names())
            for column in self.categorical_metadata_columns:
                frame[column] = meta[column].astype(str).to_numpy()
            frames.append(frame)
        result = pd.concat(frames, ignore_index=True)
        return result.loc[:, self.generated_columns]

    # ------------------------------------------------------------------
    # metadata helpers
    # ------------------------------------------------------------------
    @classmethod
    def _require_metadata(cls, metadata: pd.DataFrame | None, expected_rows: int) -> pd.DataFrame:
        if metadata is None:
            raise ValueError("Factory Doctor v3 features require machine metadata")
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
            raise ValueError("Factory Doctor v3 features require the bearings auxiliary table")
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

    def _bearing_orders_for(self, metadata: pd.DataFrame, reference: pd.DataFrame) -> np.ndarray:
        models = metadata["bearing_model"].astype(str)
        missing = sorted(set(models) - set(reference.index.astype(str)))
        if missing:
            raise ValueError(f"Bearing models missing from reference: {missing}")
        orders = reference.loc[models, list(self.bearing_order_columns)].to_numpy(dtype=np.float64)
        orders[:, 2] *= 2.0  # Ball faults knock at twice the quoted BSF order.
        return orders

    # ------------------------------------------------------------------
    # core maths
    # ------------------------------------------------------------------
    @staticmethod
    def _interp_spectrum(spectrum: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
        """Linear interpolation of an rFFT magnitude at fractional bins.

        ``spectrum`` has shape (n, bins) and ``frequencies`` (n, k); the bin
        index equals the frequency in Hz because the record is one second long.
        """
        bins = spectrum.shape[1]
        index = np.clip(frequencies, 0.0, bins - 2.0)
        low = np.floor(index).astype(np.int32)
        fraction = index - low
        expanded = np.broadcast_to(spectrum[:, None, :], (spectrum.shape[0], frequencies.shape[1], bins))
        left = np.take_along_axis(expanded, low[:, :, None], axis=2)[..., 0]
        right = np.take_along_axis(expanded, (low + 1)[:, :, None], axis=2)[..., 0]
        return left * (1.0 - fraction) + right * fraction

    def _refine_shaft_frequency(self, spectrum: np.ndarray, reported_hz: np.ndarray) -> np.ndarray:
        """Harmonic-comb search for the true shaft frequency.

        The comb uses 1X/2X/3X with decaying weights, so a weak 1X (bearing
        fault) or a strong 3X (fan blade tone) still locks onto the right
        fundamental.  The search is +/-0.5% by default, matching the stated
        tachometer tolerance; a wider grid locks onto sidebands and smears the
        high harmonics.
        """
        grid = np.linspace(-self.refine_search, self.refine_search, 61)
        orders = np.array([1.0, 2.0, 3.0])
        weights = np.array([1.0, 0.5, 0.33])
        candidates = (
            reported_hz[:, None, None]
            * (1.0 + grid)[None, :, None]
            * orders[None, None, :]
        )
        values = self._interp_spectrum(spectrum, candidates.reshape(len(spectrum), -1))
        values = values.reshape(len(spectrum), len(grid), len(orders))
        score = (values * weights).sum(axis=2)
        best = np.argmax(score, axis=1)
        return reported_hz * (1.0 + grid[best])

    def _fit_sinusoids(
        self, signals: np.ndarray, frequencies: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Joint least-squares fit of cos/sin pairs at per-row frequencies.

        Returns amplitude and phase arrays with shape (n, m).  The normal
        equations keep this fast enough for 20k rows; a small ridge handles the
        exact-coincidence case (2X = 100 Hz hum) without blowing up.
        """
        n, length = signals.shape
        count = frequencies.shape[1]
        time = np.arange(length, dtype=np.float64) / self.sampling_rate_hz
        basis = np.empty((n, length, 2 * count), dtype=np.float64)
        for index in range(count):
            phase = 2.0 * np.pi * frequencies[:, index : index + 1] * time[None, :]
            basis[:, :, 2 * index] = np.cos(phase)
            basis[:, :, 2 * index + 1] = np.sin(phase)
        transpose = basis.transpose(0, 2, 1)
        normal = transpose @ basis
        normal += self.ridge * np.eye(2 * count)[None, :, :]
        rhs = (transpose @ signals[..., None])[..., 0]
        coefficients = np.linalg.solve(normal, rhs[..., None])[..., 0]
        amplitudes = np.hypot(coefficients[:, 0::2], coefficients[:, 1::2])
        phases = np.arctan2(coefficients[:, 1::2], coefficients[:, 0::2])
        return amplitudes, phases

    def _envelope_peak_ratios(
        self, envelope_spectrum: np.ndarray, targets: np.ndarray, floor: np.ndarray
    ) -> np.ndarray:
        """Peak/floor around each target, max over +/-2 zero-padded bins."""
        resolution = self.sampling_rate_hz / self.envelope_nfft
        center = np.rint(targets / resolution).astype(np.int32)
        bins = envelope_spectrum.shape[1]
        best = np.zeros_like(targets, dtype=np.float64)
        rows = np.arange(len(envelope_spectrum))[:, None]
        for offset in range(-2, 3):
            index = np.clip(center + offset, 0, bins - 1)
            best = np.maximum(best, envelope_spectrum[rows, index])
        return best / floor[:, None]

    # ------------------------------------------------------------------
    # per-chunk features
    # ------------------------------------------------------------------
    def _chunk_features(
        self,
        signals: np.ndarray,
        metadata: pd.DataFrame,
        reference: pd.DataFrame,
    ) -> np.ndarray:
        signals = signals - signals.mean(axis=1, keepdims=True)
        n = len(signals)
        rms = np.sqrt((signals * signals).mean(axis=1))
        spectrum = np.abs(np.fft.rfft(signals, axis=1))
        power = spectrum * spectrum
        power_total = power[:, 1:].sum(axis=1) + 1e-12
        reported_hz = metadata["rpm"].to_numpy(dtype=np.float64) / 60.0
        shaft_hz = self._refine_shaft_frequency(spectrum, reported_hz)

        harmonic_amplitudes, harmonic_phases = self._fit_sinusoids(
            signals, shaft_hz[:, None] * self.harmonic_orders[None, :]
        )
        hum_amplitudes, hum_phases = self._fit_sinusoids(
            signals, np.broadcast_to(self.hum_frequencies_hz, (n, len(self.hum_frequencies_hz)))
        )

        # Local spectral floor around each harmonic (exclude the peak itself).
        floor = np.empty_like(harmonic_amplitudes)
        for index in range(len(self.harmonic_orders)):
            center = shaft_hz * self.harmonic_orders[index]
            low = np.clip(np.rint(center).astype(np.int32) - 6, 1, spectrum.shape[1] - 14)
            window = np.stack([spectrum[np.arange(n), low + step] for step in range(13)], axis=1)
            floor[:, index] = np.median(window, axis=1) + 1e-9

        columns: list[np.ndarray] = []
        # --- time domain -------------------------------------------------
        peak = np.abs(signals).max(axis=1)
        columns.extend(
            [
                rms,
                peak,
                peak / (rms + 1e-9),
                stats.kurtosis(signals, axis=1),
                stats.skew(signals, axis=1),
                np.percentile(signals, 1, axis=1),
                np.percentile(signals, 99, axis=1),
                (np.diff(np.signbit(signals).astype(np.int8), axis=1) != 0).mean(axis=1),
                np.abs(signals.max(axis=1)) / (np.abs(signals.min(axis=1)) + 1e-9),
            ]
        )
        derivative = np.diff(signals, axis=1)
        columns.extend(
            [
                np.sqrt((derivative * derivative).mean(axis=1)),
                stats.kurtosis(derivative, axis=1),
            ]
        )
        # --- spectral shape ---------------------------------------------
        spectral_prob = power / power_total[:, None]
        spectral_entropy = -(spectral_prob * np.log(spectral_prob + 1e-12)).sum(axis=1)
        spectral_flatness = np.exp(np.log(power + 1e-12).mean(axis=1)) / (power.mean(axis=1) + 1e-9)
        frequencies = np.arange(spectrum.shape[1], dtype=np.float64)
        centroid = (spectrum * frequencies[None, :]).sum(axis=1) / (spectrum.sum(axis=1) + 1e-9)
        bandwidth = np.sqrt(
            (spectrum * (frequencies[None, :] - centroid[:, None]) ** 2).sum(axis=1)
            / (spectrum.sum(axis=1) + 1e-9)
        )
        cumulative = np.cumsum(power[:, 1:], axis=1)
        rolloff = np.argmax(cumulative >= 0.95 * cumulative[:, -1:], axis=1).astype(np.float64)
        columns.extend([spectral_entropy, spectral_flatness, centroid, bandwidth, rolloff])
        for low, high in ((0, 50), (50, 100), (100, 200), (200, 400), (400, 800), (800, 1025)):
            columns.append(power[:, low:high].sum(axis=1) / power_total)
        # --- order harmonics --------------------------------------------
        for index in range(len(self.harmonic_orders)):
            amplitude = harmonic_amplitudes[:, index]
            columns.extend(
                [
                    np.log1p(amplitude),
                    amplitude / (rms + 1e-9),
                    np.log1p(amplitude / floor[:, index]),
                ]
            )
        one = harmonic_amplitudes[:, 1] + 1e-9
        two = harmonic_amplitudes[:, 3] + 1e-9
        three = harmonic_amplitudes[:, 5] + 1e-9
        high = harmonic_amplitudes[:, 5:].sum(axis=1) + 1e-9
        half = harmonic_amplitudes[:, 0] + harmonic_amplitudes[:, 2] + harmonic_amplitudes[:, 4] + 1e-9
        columns.extend(
            [
                two / one,
                three / one,
                harmonic_amplitudes[:, 6] / one,
                high / one,
                half / one,
                one / (harmonic_amplitudes.sum(axis=1) + 1e-9),
                two / (harmonic_amplitudes.sum(axis=1) + 1e-9),
                three / (harmonic_amplitudes.sum(axis=1) + 1e-9),
            ]
        )
        # Phase coupling: quadratic phase coupling is a classic looseness /
        # misalignment signature that magnitude-only features cannot see.
        for order, index in ((1.0, 1), (1.5, 2), (2.0, 3), (2.5, 4), (3.0, 5)):
            delta = harmonic_phases[:, index] - order * harmonic_phases[:, 1]
            columns.extend([np.cos(delta), np.sin(delta)])
        # --- hum ----------------------------------------------------------
        for index in range(len(self.hum_frequencies_hz)):
            amplitude = hum_amplitudes[:, index]
            columns.extend(
                [
                    np.log1p(amplitude),
                    amplitude / (rms + 1e-9),
                ]
            )
        columns.extend(
            [
                hum_amplitudes[:, 1] / (hum_amplitudes[:, 0] + 1e-9),
                hum_amplitudes[:, 2] / (hum_amplitudes[:, 0] + 1e-9),
            ]
        )
        delta_100 = hum_phases[:, 1] - 2.0 * hum_phases[:, 0]
        delta_150 = hum_phases[:, 2] - 3.0 * hum_phases[:, 0]
        columns.extend([np.cos(delta_100), np.sin(delta_100), np.cos(delta_150), np.sin(delta_150)])
        for multiple in (1.0, 2.0, 3.0):
            distance = np.minimum(
                np.abs(multiple * shaft_hz - 50.0), np.abs(multiple * shaft_hz - 100.0)
            )
            columns.append(np.exp(-(distance / 2.0) ** 2))
        # --- envelope -----------------------------------------------------
        bearing_orders = self._bearing_orders_for(metadata, reference)
        envelope_targets = np.column_stack(
            [
                shaft_hz * bearing_orders[:, 0],
                shaft_hz * bearing_orders[:, 1],
                shaft_hz * bearing_orders[:, 2],
                shaft_hz * bearing_orders[:, 3],
                shaft_hz * (bearing_orders[:, 0] - 1.0),
                shaft_hz * (bearing_orders[:, 0] + 1.0),
                shaft_hz * (bearing_orders[:, 1] - 1.0),
                shaft_hz * (bearing_orders[:, 1] + 1.0),
                shaft_hz,
                2.0 * shaft_hz,
                3.0 * shaft_hz,
            ]
        )
        band_ratios = np.empty((n, len(self.envelope_bands), envelope_targets.shape[1]))
        band_kurtosis = np.empty((n, len(self.envelope_bands)))
        band_crest = np.empty((n, len(self.envelope_bands)))
        for band_index, sos in enumerate(self._sos_bands):
            filtered = sosfiltfilt(sos, signals, axis=1)
            envelope = np.abs(hilbert(filtered, axis=1))
            envelope = envelope - envelope.mean(axis=1, keepdims=True)
            envelope_spectrum = np.abs(
                np.fft.rfft(envelope, n=self.envelope_nfft, axis=1)
            )
            floor = np.median(envelope_spectrum[:, 2:1200], axis=1) + 1e-9
            band_ratios[:, band_index, :] = self._envelope_peak_ratios(
                envelope_spectrum, envelope_targets, floor
            )
            band_kurtosis[:, band_index] = stats.kurtosis(filtered, axis=1)
            band_crest[:, band_index] = np.abs(filtered).max(axis=1) / (
                filtered.std(axis=1) + 1e-9
            )
        envelope_max = band_ratios.max(axis=1)
        envelope_argmax = band_ratios.argmax(axis=1).astype(np.float64)
        for index in range(envelope_max.shape[1]):
            columns.append(np.log1p(envelope_max[:, index]))
        for index in range(envelope_max.shape[1]):
            columns.append(envelope_argmax[:, index])
        for band_index in range(len(self.envelope_bands)):
            for target_index in (0, 1):
                columns.append(np.log1p(band_ratios[:, band_index, target_index]))
        for band_index in range(len(self.envelope_bands)):
            columns.extend([band_kurtosis[:, band_index], band_crest[:, band_index]])
        # --- metadata ------------------------------------------------------
        for column in self.numerical_metadata_columns:
            columns.append(metadata[column].to_numpy(dtype=np.float64))
        return np.column_stack(columns).astype(np.float32)

    # ------------------------------------------------------------------
    # names
    # ------------------------------------------------------------------
    @classmethod
    def _envelope_target_names(cls) -> list[str]:
        return [
            "bpfo",
            "bpfi",
            "bsf2",
            "ftf",
            "bpfo_lo",
            "bpfo_hi",
            "bpfi_lo",
            "bpfi_hi",
            "shaft1",
            "shaft2",
            "shaft3",
        ]

    @classmethod
    def _numeric_feature_names(cls) -> list[str]:
        names = [
            "rms",
            "peak",
            "crest",
            "kurtosis",
            "skew",
            "p01",
            "p99",
            "zero_crossing_rate",
            "pos_neg_ratio",
            "derivative_rms",
            "derivative_kurtosis",
            "spectral_entropy",
            "spectral_flatness",
            "spectral_centroid",
            "spectral_bandwidth",
            "spectral_rolloff",
        ]
        names.extend(f"band_energy_{low}_{high}" for low, high in ((0, 50), (50, 100), (100, 200), (200, 400), (400, 800), (800, 1025)))
        for order in cls.harmonic_orders:
            names.extend([f"order_{order:g}_log_amp", f"order_{order:g}_rel_rms", f"order_{order:g}_snr"])
        names.extend(
            [
                "ratio_2x_1x",
                "ratio_3x_1x",
                "ratio_4x_1x",
                "ratio_high_1x",
                "ratio_half_1x",
                "share_1x",
                "share_2x",
                "share_3x",
            ]
        )
        for order in (1.0, 1.5, 2.0, 2.5, 3.0):
            names.extend([f"phase_cos_{order:g}x", f"phase_sin_{order:g}x"])
        for frequency in cls.hum_frequencies_hz:
            names.extend([f"hum_{frequency:g}_log_amp", f"hum_{frequency:g}_rel_rms"])
        names.extend(["hum_ratio_100_50", "hum_ratio_150_50"])
        names.extend(["hum_phase_cos_100", "hum_phase_sin_100", "hum_phase_cos_150", "hum_phase_sin_150"])
        names.extend(["near_hum_1x", "near_hum_2x", "near_hum_3x"])
        targets = cls._envelope_target_names()
        names.extend(f"env_max_{target}" for target in targets)
        names.extend(f"env_band_{target}" for target in targets)
        for band_index in range(len(cls.envelope_bands)):
            names.extend([f"env_band{band_index}_{target}" for target in targets[:2]])
        for band_index in range(len(cls.envelope_bands)):
            names.extend([f"env_band{band_index}_kurtosis", f"env_band{band_index}_crest"])
        names.extend(cls.numerical_metadata_columns)
        return names

    def _feature_names(self) -> list[str]:
        return [*self._numeric_feature_names(), *self.categorical_metadata_columns]
