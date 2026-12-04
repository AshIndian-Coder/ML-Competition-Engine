from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_engine.core.config import FeaturesConfig, PreprocessingConfig
from ml_engine.core.exceptions import ChecksumMismatchError
from ml_engine.features.tabular import TabularFeatureEngineer
from ml_engine.features.timeseries import TimeSeriesFeatureExtractor
from ml_engine.preprocessing.base import BasePreprocessor
from ml_engine.preprocessing.tabular import TabularPreprocessor
from ml_engine.preprocessing.timeseries import TimeSeriesPreprocessor
from ml_engine.preprocessing.vision import VisionPreprocessor


@pytest.mark.unit
def test_tabular_preprocessing_and_unseen_categories_persistence(tmp_path: Path) -> None:
    train_df = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0],
            "b": [10.0, 20.0, 30.0, 40.0],
            "cat": ["x", "y", "x", None],
        }
    )
    test_df = pd.DataFrame(
        {
            "a": [5.0, np.nan],
            "b": [15.0, 25.0],
            "cat": ["unseen_cat", "x"],
        }
    )
    fe = TabularFeatureEngineer(FeaturesConfig(), ["a", "b", "cat"])
    tr_f = fe.fit_transform(train_df)
    te_f = fe.transform(test_df)
    assert "__row_missing_count" in tr_f.columns

    prep = TabularPreprocessor(PreprocessingConfig(), list(tr_f.columns))
    x_tr = prep.fit_transform(tr_f, is_train=True)
    x_te = prep.transform(te_f, is_train=False)
    assert x_tr.shape[0] == 4 and x_te.shape[0] == 2
    assert not np.isnan(x_te).any()

    prep.save(tmp_path, name="fold_0_prep")
    reloaded = BasePreprocessor.load(tmp_path, name="fold_0_prep")
    np.testing.assert_allclose(x_te, reloaded.transform(te_f, is_train=False))

    (tmp_path / "fold_0_prep.joblib").write_bytes(b"corrupted")
    with pytest.raises(ChecksumMismatchError):
        BasePreprocessor.load(tmp_path, name="fold_0_prep")


@pytest.mark.unit
def test_timeseries_and_vision_preprocessors() -> None:
    rng = np.random.default_rng(11)
    signals = rng.normal(5.0, 2.0, size=(16, 2, 48)).astype(np.float32)
    ts_fe = TimeSeriesFeatureExtractor(FeaturesConfig())
    feats = ts_fe.fit_transform(signals)
    assert feats.shape[0] == 16 and feats.shape[1] >= 16

    ts_prep = TimeSeriesPreprocessor(PreprocessingConfig())
    norm_sig = ts_prep.fit_transform(signals)
    short_sig = ts_prep.transform(signals[:, :, :30])
    assert norm_sig.shape == (16, 2, 48)
    assert short_sig.shape == (16, 2, 48)

    imgs = rng.integers(0, 255, size=(8, 3, 32, 32), dtype=np.uint8).astype(np.float32)
    v_prep = VisionPreprocessor(PreprocessingConfig(augment_train=True))
    v_tr = v_prep.fit_transform(imgs, is_train=True)
    v_te = v_prep.transform(imgs, is_train=False)
    assert v_tr.shape == (8, 3, 32, 32) and v_te.shape == (8, 3, 32, 32)
