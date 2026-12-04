"""Physics-guided low-severity fault synthesis for Factory Doctor.

The ensemble's remaining errors are dominated by ultra-quiet faults called
healthy: the training distribution simply contains too few examples near the
detection boundary.  This module manufactures exactly those examples from the
provided training data — no outside data, no test rows, no hand-labeling:

* ``imbalance``    = healthy signal + a clean sinusoid at 1X (random phase),
* ``misalignment`` = healthy signal + 2X with a little 3X and raised 1X.

Amplitudes are sampled *relative to each row's own measured 1X amplitude*,
log-uniformly across the barely-detectable regime, so the augmented rows cover
precisely the low-severity tail where the model currently fails.

Used inside each outer training fold only.  Validation rows are never
augmented, and the synthesis uses nothing but the row's own signal and its
tachometer RPM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FS = 2048.0
N = 2048


def _ls_amplitude(signal: np.ndarray, freq_hz: float) -> float:
    """Least-squares sinusoid amplitude at an exact frequency."""
    t = np.arange(N, dtype=np.float64) / FS
    design = np.column_stack(
        [np.cos(2 * np.pi * freq_hz * t), np.sin(2 * np.pi * freq_hz * t), np.ones(N)]
    )
    coef, *_ = np.linalg.lstsq(design, signal, rcond=None)
    return float(np.hypot(coef[0], coef[1]))


def synthesize_low_severity_faults(
    healthy_signals: np.ndarray,
    healthy_metadata: pd.DataFrame,
    per_class: int,
    rng: np.random.Generator,
    ratio_low: float = 0.05,
    ratio_high: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return (signals, labels, metadata) for synthetic quiet faults.

    Labels use the repository class order: imbalance=2, misalignment=4.
    ``healthy_signals`` must be raw float signals aligned with the metadata.
    Each output row copies a random healthy machine's metadata (the machine
    context is unchanged; only the vibration gains a fault component).
    """
    healthy_signals = np.asarray(healthy_signals, dtype=np.float32)
    count = len(healthy_signals)
    if count == 0:
        raise ValueError("Need healthy rows to synthesize faults")

    t = np.arange(N, dtype=np.float64) / FS
    rows: list[np.ndarray] = []
    labels: list[int] = []
    meta_rows: list[int] = []

    for label, n_rows in ((2, per_class), (4, per_class)):
        chosen = rng.integers(0, count, size=n_rows)
        ratios = np.exp(rng.uniform(np.log(ratio_low), np.log(ratio_high), size=n_rows))
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_rows)
        for row, ratio, phase in zip(chosen, ratios, phases):
            base = healthy_signals[row].astype(np.float64)
            base = base - base.mean()
            shaft_hz = float(healthy_metadata.iloc[row]["rpm"]) / 60.0
            a1 = _ls_amplitude(base, shaft_hz)
            delta = max(ratio * a1, 1e-4)
            if label == 2:  # imbalance: pure 1X excess
                fault = delta * np.sin(2 * np.pi * shaft_hz * t + phase)
            else:  # misalignment: 2X + some 3X + raised 1X
                fault = (
                    delta * np.sin(2 * np.pi * 2.0 * shaft_hz * t + phase)
                    + 0.4 * delta * np.sin(2 * np.pi * 3.0 * shaft_hz * t + 0.7 * phase)
                    + 0.3 * delta * np.sin(2 * np.pi * shaft_hz * t + 1.3 * phase)
                )
            rows.append((base + fault).astype(np.float32))
            labels.append(label)
            meta_rows.append(int(row))

    signals = np.stack(rows).astype(np.float32)
    metadata = healthy_metadata.iloc[np.asarray(meta_rows)].reset_index(drop=True)
    return signals, np.asarray(labels, dtype=np.int64), metadata
