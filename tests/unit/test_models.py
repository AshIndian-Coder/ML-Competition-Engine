from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ChecksumMismatchError
from ml_engine.models.base import BaseModelAdapter
from ml_engine.models.registry import create_model_adapter, list_registered_models


@pytest.mark.unit
@pytest.mark.parametrize("family", ["dummy", "linear", "random_forest", "xgboost", "lightgbm", "catboost"])
def test_tabular_model_adapters_binary_and_regression(family: str, tmp_path: Path) -> None:
    assert family in list_registered_models()
    rng = np.random.default_rng(7)
    x = rng.normal(size=(48, 5)).astype(np.float32)
    y_bin = np.array(["neg" if v < 0 else "pos" for v in x[:, 0]])
    adapter = create_model_adapter(
        family,
        TaskType.BINARY,
        params={"n_estimators": 20, "iterations": 20, "random_state": 7},
        class_ordering=["neg", "pos"],
    )
    adapter.fit(x, y_bin)
    proba = adapter.predict_proba(x[:10])
    assert proba.shape == (10, 2)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(10), atol=1e-5)

    model_dir = tmp_path / family
    adapter.save(model_dir, experiment_id=f"EXP_{family}")
    loaded = BaseModelAdapter.load(model_dir)
    np.testing.assert_allclose(proba, loaded.predict_proba(x[:10]), atol=1e-5)

    y_reg = (2.0 * x[:, 0] - x[:, 1]).astype(np.float64)
    reg_adapter = create_model_adapter(
        family,
        TaskType.REGRESSION,
        params={"n_estimators": 20, "iterations": 20, "random_state": 7},
    )
    reg_adapter.fit(x, y_reg)
    preds = reg_adapter.predict(x[:8])
    assert preds.shape == (8,)


@pytest.mark.unit
def test_timeseries_and_vision_neural_adapters_and_tamper_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    sig = rng.normal(size=(20, 2, 32)).astype(np.float32)
    y = np.array(["0" if i % 2 == 0 else "1" for i in range(20)])

    for ts_family in ("feature_based", "cnn_1d"):
        ts_adapter = create_model_adapter(
            ts_family,
            TaskType.BINARY,
            params={"epochs": 2, "batch_size": 8, "max_iter": 20},
            class_ordering=["0", "1"],
        )
        ts_adapter.fit(sig, y)
        p = ts_adapter.predict_proba(sig[:6])
        assert p.shape == (6, 2)
        mdir = tmp_path / ts_family
        ts_adapter.save(mdir, experiment_id=f"EXP_{ts_family}")
        reloaded = BaseModelAdapter.load(mdir)
        np.testing.assert_allclose(p, reloaded.predict_proba(sig[:6]), atol=1e-5)

    imgs = rng.uniform(0.0, 1.0, size=(12, 3, 32, 32)).astype(np.float32)
    y_img = np.array(["cat" if i % 2 == 0 else "dog" for i in range(12)])
    for vis_family in ("cnn", "resnet", "efficientnet"):
        vis_adapter = create_model_adapter(
            vis_family,
            TaskType.BINARY,
            params={"epochs": 1, "batch_size": 4, "pretrained": False},
            class_ordering=["cat", "dog"],
        )
        vis_adapter.fit(imgs, y_img)
        vp = vis_adapter.predict_proba(imgs[:4])
        assert vp.shape == (4, 2)
        vdir = tmp_path / vis_family
        manifest = vis_adapter.save(vdir, experiment_id=f"EXP_{vis_family}")
        loaded_vis = BaseModelAdapter.load(vdir)
        np.testing.assert_allclose(vp, loaded_vis.predict_proba(imgs[:4]), atol=1e-5)

        first_file = vdir / "model_artifacts" / manifest.files[0].filename
        first_file.write_bytes(b"tampered_weights")
        with pytest.raises(ChecksumMismatchError):
            BaseModelAdapter.load(vdir)
