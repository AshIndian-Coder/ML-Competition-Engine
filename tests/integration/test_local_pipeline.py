from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from tests.fixtures.synthetic_images import create_vision_fixture
from tests.fixtures.synthetic_tabular import (
    create_multiclass_tabular_fixture,
    create_multilabel_tabular_fixture,
    create_regression_tabular_fixture,
)
from tests.fixtures.synthetic_timeseries import create_signal_timeseries_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.orchestration.competition import CompetitionOrchestrator

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_local_pipelines_across_tasks_and_modalities(tmp_path: Path) -> None:
    mc_dir = tmp_path / "mc"
    mc_cfg = create_multiclass_tabular_fixture(mc_dir)
    shutil.copytree(REPO_ROOT / "configs", mc_dir / "configs")
    mc_orch = CompetitionOrchestrator(resolve_engine_config(mc_cfg), root_dir=mc_dir)
    mc_out = mc_orch.run_full_local_pipeline()
    assert mc_out["reproduction_verified"] is True

    opt_res, opt_exp = mc_orch.optimize_and_train(mc_out["run_id"], "random_forest", n_trials=2)
    assert opt_res.trials_completed == 2
    assert opt_exp.selected_score is not None

    reg_dir = tmp_path / "reg"
    reg_cfg = create_regression_tabular_fixture(reg_dir)
    reg_orch = CompetitionOrchestrator(resolve_engine_config(reg_cfg), root_dir=reg_dir)
    reg_out = reg_orch.run_full_local_pipeline()
    assert reg_out["reproduction_verified"] is True

    ml_dir = tmp_path / "ml"
    ml_cfg = create_multilabel_tabular_fixture(ml_dir)
    ml_orch = CompetitionOrchestrator(resolve_engine_config(ml_cfg), root_dir=ml_dir)
    ml_out = ml_orch.run_full_local_pipeline()
    assert ml_out["reproduction_verified"] is True

    ts_dir = tmp_path / "ts"
    ts_cfg = create_signal_timeseries_fixture(ts_dir, temporal_split=True)
    ts_orch = CompetitionOrchestrator(resolve_engine_config(ts_cfg), root_dir=ts_dir)
    ts_out = ts_orch.run_full_local_pipeline()
    assert ts_out["reproduction_verified"] is True

    vis_dir = tmp_path / "vis"
    vis_cfg = create_vision_fixture(vis_dir)
    vis_orch = CompetitionOrchestrator(resolve_engine_config(vis_cfg), root_dir=vis_dir)
    vis_out = vis_orch.run_full_local_pipeline()
    assert vis_out["reproduction_verified"] is True
