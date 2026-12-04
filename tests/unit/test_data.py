from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.exceptions import DataIntegrityError
from ml_engine.data.cache import DatasetCache
from ml_engine.data.integrity import run_integrity_checks
from ml_engine.data.io import load_competition_bundle
from ml_engine.data.manifest import build_dataset_manifest
from ml_engine.data.profiling import generate_data_profile, render_profile_html
from ml_engine.runtime.paths import ProjectPaths


@pytest.mark.unit
def test_data_loading_manifest_eda_and_cache(tmp_path: Path) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    cfg = resolve_engine_config(cfg_path)
    paths = ProjectPaths.from_root(tmp_path)
    bundle = load_competition_bundle(cfg.competition, paths)
    report = run_integrity_checks(bundle, cfg.competition, strict=True)
    assert report.passed
    assert report.train_rows == 120
    assert report.test_rows == 40

    manifest = build_dataset_manifest(bundle, cfg.competition, tmp_path)
    assert len(manifest.dataset_hash) == 64
    assert manifest.target_info is not None
    assert manifest.target_info.classes == ["0", "1"]

    profile = generate_data_profile(bundle, cfg.competition)
    html_out = render_profile_html(profile)
    assert "synth_binary_tabular" in html_out
    assert profile["feature_count"] == 4

    cache = DatasetCache(paths.cache_data_dir)
    cache.put_dataframe(manifest.dataset_hash, {"step": "fe_v1"}, bundle.train_df)
    hit = cache.get_dataframe(manifest.dataset_hash, {"step": "fe_v1"})
    assert hit is not None and len(hit) == len(bundle.train_df)
    miss = cache.get_dataframe("different_dataset_hash", {"step": "fe_v1"})
    assert miss is None


@pytest.mark.unit
def test_integrity_detects_duplicate_and_overlapping_ids(tmp_path: Path) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    cfg = resolve_engine_config(cfg_path)
    paths = ProjectPaths.from_root(tmp_path)
    bundle = load_competition_bundle(cfg.competition, paths)

    bad_test = bundle.test_df.copy()
    bad_test.loc[0, "id"] = bundle.train_df.loc[0, "id"]
    bundle.test_df = bad_test
    with pytest.raises(DataIntegrityError):
        run_integrity_checks(bundle, cfg.competition, strict=True)

    bundle2 = load_competition_bundle(cfg.competition, paths)
    bad_train = pd.concat([bundle2.train_df, bundle2.train_df.iloc[[0]]], ignore_index=True)
    bad_train["num_1"] = np.inf
    bundle2.train_df = bad_train
    with pytest.raises(DataIntegrityError):
        run_integrity_checks(bundle2, cfg.competition, strict=True)
