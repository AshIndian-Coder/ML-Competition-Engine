from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_engine.features.factory_doctor import FactoryDoctorFeatureExtractor


@pytest.mark.unit
def test_factory_doctor_features_combine_signal_metadata_and_bearing_reference() -> None:
    rng = np.random.default_rng(21)
    signals = rng.normal(size=(6, 2048)).astype(np.float32)
    metadata = pd.DataFrame(
        {
            "rpm": [1200, 1500, 1800, 1200, 1500, 1800],
            "load_pct": [30, 40, 50, 60, 70, 80],
            "power_kw": [3.0, 5.0, 7.5, 3.0, 5.0, 7.5],
            "age_years": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "temperature_c": [35.0, 36.0, 37.0, 38.0, 39.0, 40.0],
            "machine_type": ["fan", "pump", "fan", "pump", "fan", "pump"],
            "bearing_model": ["6205", "6206", "6205", "6206", "6205", "6206"],
            "sensor_mount": ["motor_base", "bearing_housing", "motor_base", "bearing_housing", "motor_base", "bearing_housing"],
        }
    )
    bearings = pd.DataFrame(
        {
            "bearing_model": ["6205", "6206"],
            "bpfo_order": [3.585, 3.572],
            "bpfi_order": [5.415, 5.428],
            "bsf_order": [2.357, 2.322],
            "ftf_order": [0.398, 0.397],
        }
    )

    extractor = FactoryDoctorFeatureExtractor()
    train_features = extractor.fit_transform(signals[:4], metadata.iloc[:4], bearings)
    test_features = extractor.transform(signals[4:], metadata.iloc[4:], bearings)

    assert train_features.shape[1] == 63
    assert list(train_features.columns) == list(test_features.columns)
    assert "order_2_to_1" in train_features.columns
    assert "envelope_bpfi_log_amp" in train_features.columns
    assert "bearing_model_6205" in train_features.columns
    assert np.isfinite(train_features.to_numpy()).all()
    assert np.isfinite(test_features.to_numpy()).all()
