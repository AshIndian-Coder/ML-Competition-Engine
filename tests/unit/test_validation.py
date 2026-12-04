from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.fixtures.synthetic_tabular import create_grouped_tabular_fixture
from tests.fixtures.synthetic_timeseries import create_signal_timeseries_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.exceptions import LeakageDetectedError
from ml_engine.data.io import load_competition_bundle
from ml_engine.runtime.paths import ProjectPaths
from ml_engine.validation.leakage_checks import (
    verify_no_split_leakage,
    verify_preprocessor_fold_scope,
)
from ml_engine.validation.manifest import create_and_validate_splits, resolve_fold_indices


@pytest.mark.unit
def test_grouped_stratified_splits_prevent_group_leakage(tmp_path: Path) -> None:
    cfg_path = create_grouped_tabular_fixture(tmp_path)
    cfg = resolve_engine_config(cfg_path)
    paths = ProjectPaths.from_root(tmp_path)
    bundle = load_competition_bundle(cfg.competition, paths)

    manifest, gen = create_and_validate_splits(
        run_id="RUN_GRP",
        train_df=bundle.train_df,
        test_df=bundle.test_df,
        id_column=cfg.competition.id_column,
        target_columns=cfg.competition.target_columns,
        task_type=cfg.competition.task_type,
        dataset_hash="hash123",
        validation_config=cfg.validation,
    )
    assert manifest.n_splits == 4
    pairs = resolve_fold_indices(bundle.train_df, cfg.competition.id_column, manifest, gen.fold_assignments)
    assert len(pairs) == 4

    leaky_pairs = [(np.array([0, 1, 2]), np.array([12, 13]))]
    with pytest.raises(LeakageDetectedError):
        verify_no_split_leakage(
            bundle.train_df,
            bundle.test_df,
            cfg.competition.id_column,
            leaky_pairs,
            group_column="patient_id",
        )


@pytest.mark.unit
def test_purged_temporal_split_and_preprocessor_scope_check(tmp_path: Path) -> None:
    cfg_path = create_signal_timeseries_fixture(tmp_path, temporal_split=True)
    cfg = resolve_engine_config(cfg_path)
    paths = ProjectPaths.from_root(tmp_path)
    bundle = load_competition_bundle(cfg.competition, paths)

    manifest, gen = create_and_validate_splits(
        run_id="RUN_TEMP",
        train_df=bundle.train_df,
        test_df=bundle.test_df,
        id_column=cfg.competition.id_column,
        target_columns=cfg.competition.target_columns,
        task_type=cfg.competition.task_type,
        dataset_hash="hash_ts",
        validation_config=cfg.validation,
    )
    assert gen.is_temporal
    assert gen.custom_payload is not None
    for tr_idx, va_idx in gen.fold_pairs:
        assert (
            bundle.train_df["timestamp"].iloc[tr_idx].max() + 2
            < bundle.train_df["timestamp"].iloc[va_idx].min()
        )

    with pytest.raises(LeakageDetectedError):
        verify_preprocessor_fold_scope(fitted_sample_count=100, expected_fold_train_count=80)
