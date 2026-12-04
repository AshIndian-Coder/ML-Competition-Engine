from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.enums import ExperimentStatus, WorkerPlatform
from ml_engine.orchestration.competition import CompetitionOrchestrator
from ml_engine.workers.kaggle import KaggleWorkerAdapter
from ml_engine.workers.protocol import create_package_zip


@pytest.mark.integration
def test_offline_kaggle_worker_zip_roundtrip_and_idempotency(tmp_path: Path) -> None:
    coord_root = tmp_path / "central"
    cfg_path = create_binary_tabular_fixture(coord_root)
    orch = CompetitionOrchestrator(resolve_engine_config(cfg_path), root_dir=coord_root)
    run_m = orch.initialize_competition_run()
    rid = run_m.run_id

    exp_m, pkg_id, out_pkg_dir = orch.coordinator().assign_and_export(
        run_id=rid,
        model_family="xgboost",
        worker_id="KAGGLE_001",
        platform=WorkerPlatform.KAGGLE,
        model_params={"n_estimators": 35, "max_depth": 4},
    )
    assert (out_pkg_dir / "bootstrap" / "engine_distribution" / "ml_engine_src.zip").exists()
    assert (out_pkg_dir / "checksums.sha256").exists()

    kaggle_env = tmp_path / "kaggle_vm"
    kaggle_input = kaggle_env / "input" / "synth_binary_tabular"
    kaggle_input.mkdir(parents=True)
    for fname in ("train.csv", "test.csv", "sample_submission.csv"):
        (kaggle_input / fname).write_bytes((coord_root / "data" / "raw" / fname).read_bytes())

    kaggle_working = kaggle_env / "working"
    kaggle_worker = KaggleWorkerAdapter(
        worker_id="KAGGLE_001",
        kaggle_input_root=kaggle_env / "input",
        kaggle_working_root=kaggle_working,
    )
    result_pkg_dir = kaggle_worker.run_package(outgoing_package_dir=out_pkg_dir)
    transferred_zip = create_package_zip(result_pkg_dir, tmp_path / f"{pkg_id}.zip")

    test_ids = orch.load_bundle().test_df["id"].astype(str).tolist()
    report_1 = orch.coordinator().collect_worker_result(
        run_id=rid,
        package_source=transferred_zip,
        competition_config=orch.engine_config.competition,
        expected_test_ids=test_ids,
    )
    assert report_1.status == "accepted"
    assert report_1.idempotent_skip is False
    assert exp_m.experiment_id in report_1.accepted_experiment_ids

    reloaded_exp = orch.artifact_store.load_experiment_manifest(rid, exp_m.experiment_id)
    assert reloaded_exp.status == ExperimentStatus.IMPORTED
    assert reloaded_exp.selected_score is not None

    report_2 = orch.coordinator().collect_worker_result(
        run_id=rid,
        package_source=transferred_zip,
        competition_config=orch.engine_config.competition,
        expected_test_ids=test_ids,
    )
    assert report_2.status == "already_imported"
    assert report_2.idempotent_skip is True
