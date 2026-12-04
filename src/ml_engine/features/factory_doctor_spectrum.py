"""Order-synchronous spectral representation for Factory Doctor.

Every row is transformed independently.  No means, variances, category levels
or other statistics are estimated across machines, so this representation can
be computed once without leaking validation information into a training fold.

The five channels are:

* fixed-frequency log spectrum (electrical hum and resonance context);
* log spectrum resampled onto shaft orders (RPM-invariant harmonics);
* three envelope log spectra on shaft orders (RPM-invariant bearing knocks).

A one-second record makes raw FFT bin k exactly k Hz.  The envelope FFT is
zero-padded before interpolation onto the order grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt


@dataclass(frozen=True)
class OrderSpectrumConfig:
    sampling_rate_hz: float = 2048.0
    max_order: float = 16.0
    points: int = 257
    envelope_nfft: int = 4096
    envelope_bands: tuple[tuple[float, float], ...] = (
        (300.0, 600.0),
        (450.0, 800.0),
        (600.0, 1000.0),
    )

    @property
    def channel_names(self) -> tuple[str, ...]:
        return (
            "raw_fixed_hz",
            "raw_order",
            *(f"envelope_{int(low)}_{int(high)}_order" for low, high in self.envelope_bands),
        )

    @property
    def order_grid(self) -> np.ndarray:
        return np.linspace(0.0, self.max_order, self.points, dtype=np.float64)


def _interpolate_rows(
    spectrum: np.ndarray, frequencies_hz: np.ndarray, resolution_hz: float
) -> np.ndarray:
    """Interpolate an rFFT magnitude array at per-row target frequencies."""
    bins = spectrum.shape[1]
    index = np.clip(frequencies_hz / resolution_hz, 0.0, bins - 2.0)
    low = np.floor(index).astype(np.int64)
    fraction = index - low
    rows = np.arange(spectrum.shape[0])[:, None]
    left = spectrum[rows, low]
    right = spectrum[rows, low + 1]
    return left * (1.0 - fraction) + right * fraction


def _centred_log_channel(values: np.ndarray) -> np.ndarray:
    values = np.log1p(np.maximum(values, 0.0))
    values -= np.median(values, axis=1, keepdims=True)
    return values.astype(np.float32)


def build_order_spectrum(
    signals: np.ndarray,
    metadata: pd.DataFrame,
    config: OrderSpectrumConfig | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Return a float32 array shaped ``(rows, 5, points)``.

    ``metadata`` must contain the tachometer ``rpm`` column and be aligned with
    ``signals``.  The transform is deterministic and uses only each row itself.
    """
    config = config or OrderSpectrumConfig()
    signals = np.asarray(signals)
    if signals.ndim != 2 or signals.shape[1] != int(config.sampling_rate_hz):
        raise ValueError("Expected one-second 2048-sample signals")
    if "rpm" not in metadata.columns:
        raise ValueError("Order-spectrum features require metadata.rpm")
    if len(metadata) != len(signals):
        raise ValueError("Signal and metadata row counts must match")
    if len(config.order_grid) != config.points:
        raise ValueError("Invalid order grid")

    filters = [
        butter(4, [low, high], btype="bandpass", fs=config.sampling_rate_hz, output="sos")
        for low, high in config.envelope_bands
    ]
    fixed_grid = np.linspace(0.0, config.sampling_rate_hz / 2.0, config.points)
    order_grid = config.order_grid
    output = np.empty(
        (len(signals), 2 + len(filters), config.points), dtype=np.float32
    )

    for start in range(0, len(signals), batch_size):
        stop = min(start + batch_size, len(signals))
        chunk = np.asarray(signals[start:stop], dtype=np.float32)
        chunk = chunk - chunk.mean(axis=1, keepdims=True)
        shaft_hz = (
            metadata.iloc[start:stop]["rpm"].to_numpy(dtype=np.float64) / 60.0
        )
        if (shaft_hz <= 0).any():
            raise ValueError("rpm must be positive")
        target_orders = shaft_hz[:, None] * order_grid[None, :]
        rms = np.sqrt(np.mean(chunk * chunk, axis=1)) + 1e-8

        spectrum = np.abs(np.fft.rfft(chunk, axis=1))
        scaled = spectrum / rms[:, None]
        fixed = _interpolate_rows(scaled, np.broadcast_to(fixed_grid, target_orders.shape), 1.0)
        ordered = _interpolate_rows(scaled, target_orders, 1.0)
        channels = [_centred_log_channel(fixed), _centred_log_channel(ordered)]

        for sos in filters:
            filtered = sosfiltfilt(sos, chunk, axis=1)
            envelope = np.abs(hilbert(filtered, axis=1))
            envelope = envelope - envelope.mean(axis=1, keepdims=True)
            envelope_scale = np.sqrt(np.mean(envelope * envelope, axis=1)) + 1e-8
            envelope_spectrum = np.abs(
                np.fft.rfft(envelope, n=config.envelope_nfft, axis=1)
            )
            envelope_spectrum /= envelope_scale[:, None]
            envelope_resolution = config.sampling_rate_hz / config.envelope_nfft
            ordered_envelope = _interpolate_rows(
                envelope_spectrum, target_orders, envelope_resolution
            )
            channels.append(_centred_log_channel(ordered_envelope))

        output[start:stop] = np.stack(channels, axis=1)

    if not np.isfinite(output).all():
        raise RuntimeError("Order-spectrum representation contains non-finite values")
    return np.ascontiguousarray(output, dtype=np.float32)
