from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import (
    load_model_config,
    load_runtime_config,
    load_search_space_config,
    resolve_engine_config,
)
from ml_engine.core.exceptions import ConfigurationError

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_deferred_example_competition_placeholder_raises_cleanly() -> None:
    placeholder = REPO_ROOT / "configs" / "competitions" / "example.yaml"
    with pytest.raises(ConfigurationError):
        resolve_engine_config(placeholder, defaults_path=REPO_ROOT / "configs" / "defaults.yaml")


@pytest.mark.unit
def test_all_repository_model_runtime_and_search_space_configs_valid() -> None:
    for rname in ("local.yaml", "kaggle.yaml"):
        rcfg = load_runtime_config(REPO_ROOT / "configs" / "runtimes" / rname)
        assert rcfg.max_cpu_workers >= 1
    for mname in (
        "random_forest.yaml",
        "xgboost.yaml",
        "lightgbm.yaml",
        "catboost.yaml",
        "neural_network.yaml",
    ):
        mcfg = load_model_config(REPO_ROOT / "configs" / "models" / mname)
        assert mcfg.model_family
        scfg = load_search_space_config(REPO_ROOT / "configs" / "search_spaces" / mname)
        assert len(scfg.parameters) >= 2


@pytest.mark.unit
def test_resolve_engine_config_merging_and_overrides(tmp_path: Path) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    resolved = resolve_engine_config(
        competition_config_path=cfg_path,
        defaults_path=REPO_ROOT / "configs" / "defaults.yaml",
        runtime_path=REPO_ROOT / "configs" / "runtimes" / "local.yaml",
        overrides={"seed": 999, "validation": {"n_splits": 5}},
    )
    assert resolved.seed == 999
    assert resolved.validation.n_splits == 5
    assert resolved.competition.competition_id == "synth_binary_tabular"
