from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.enums import EnsembleStrategy, WorkerPlatform
from ml_engine.core.exceptions import ChecksumMismatchError, SplitCompatibilityError
from ml_engine.ensemble.alignment import align_experiment_predictions
from ml_engine.orchestration.competition import CompetitionOrchestrator
from ml_engine.workers.kaggle import KaggleWorkerAdapter
from ml_engine.workers.protocol import write_checksums_file


@pytest.mark.integration
def test_complete_nested_artifact_lifecycle_filesystem_hierarchy(tmp_path: Path) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    orch = CompetitionOrchestrator(resolve_engine_config(cfg_path), root_dir=tmp_path)

    run_manifest = orch.initialize_competition_run()
    run_id = run_manifest.run_id
    assert run_id.startswith("RUN_")

    run_dir = tmp_path / "artifacts" / "runs" / run_id
    assert (run_dir / "run_manifest.json").is_file()
    assert (run_dir / "data" / "dataset_manifest.json").is_file()
    assert not (run_dir / "data" / "train.csv").exists()
    assert (run_dir / "splits" / "split_manifest.json").is_file()
    assert (run_dir / "splits" / "fold_assignments.parquet").is_file()
    assert (run_dir / "splits" / "custom_splits").is_dir()

    orch.run_eda(run_id)
    assert (run_dir / "reports" / "data_profile.json").is_file()
    assert (run_dir / "reports" / "data_profile.html").is_file()
    assert (run_dir / "logs" / "run.log").is_file()

    exp_local_1 = orch.run_candidate_experiment(run_id, "linear", worker_id="LOCAL_001")
    exp_local_2 = orch.run_candidate_experiment(
        run_id, "random_forest", {"n_estimators": 30}, worker_id="LOCAL_001"
    )

    exp_kaggle, pkg_id, out_pkg_dir = orch.coordinator().assign_and_export(
        run_id=run_id,
        model_family="lightgbm",
        worker_id="KAGGLE_001",
        platform=WorkerPlatform.KAGGLE,
        model_params={"n_estimators": 30},
    )
    for req_out in (
        "package_manifest.json",
        "experiment_config.json",
        "dataset_manifest.json",
        "split_manifest.json",
        "fold_assignments.parquet",
        "input_spec.json",
        "bootstrap/engine_distribution/ml_engine_src.zip",
        "bootstrap/kaggle_requirements.txt",
        "checksums.sha256",
        "README.txt",
    ):
        assert (out_pkg_dir / req_out).exists()

    kaggle_worker = KaggleWorkerAdapter(worker_id="KAGGLE_001")
    ext_incoming_dir = tmp_path / "remote_kaggle" / pkg_id
    kaggle_worker.run_package(
        outgoing_package_dir=out_pkg_dir,
        explicit_data_dir=tmp_path / "data" / "raw",
        output_package_dir=ext_incoming_dir,
    )

    bad_pkg_checksum = tmp_path / "bad_checksum" / "PKG_CORRUPT"
    import shutil

    shutil.copytree(ext_incoming_dir, bad_pkg_checksum)
    (bad_pkg_checksum / "metrics.json").write_text('{"tampered": true}', encoding="utf-8")
    test_ids = orch.load_bundle().test_df["id"].astype(str).tolist()
    with pytest.raises(ChecksumMismatchError):
        orch.coordinator().collect_worker_result(
            run_id, bad_pkg_checksum, orch.engine_config.competition, test_ids, strict=True
        )

    bad_pkg_split = tmp_path / "bad_split" / "PKG_BAD_SPLIT"
    shutil.copytree(ext_incoming_dir, bad_pkg_split)
    wm_data = json.loads((bad_pkg_split / "worker_manifest.json").read_text(encoding="utf-8"))
    wm_data["package_id"] = "PKG_BAD_SPLIT"
    wm_data["split_hash"] = "wrong_split_hash_999"
    (bad_pkg_split / "worker_manifest.json").write_text(json.dumps(wm_data), encoding="utf-8")
    write_checksums_file(bad_pkg_split)
    with pytest.raises(SplitCompatibilityError):
        orch.coordinator().collect_worker_result(
            run_id, bad_pkg_split, orch.engine_config.competition, test_ids, strict=True
        )

    import_report = orch.coordinator().collect_worker_result(
        run_id, ext_incoming_dir, orch.engine_config.competition, test_ids, strict=True
    )
    assert import_report.status == "accepted"
    assert import_report.checksum_verified is True

    staged_in_dir = tmp_path / "artifacts" / "worker_packages" / "incoming" / pkg_id
    for req_in in (
        "worker_manifest.json",
        "experiment_config.json",
        "environment.json",
        "metrics.json",
        "predictions/oof_predictions.parquet",
        "predictions/test_predictions.parquet",
        "models",
        "checkpoints",
        "logs",
        "checksums.sha256",
    ):
        assert (staged_in_dir / req_in).exists()

    for eid in (exp_local_1.experiment_id, exp_local_2.experiment_id, exp_kaggle.experiment_id):
        edir = run_dir / "experiments" / eid
        assert (edir / "experiment_manifest.json").is_file()
        assert (edir / "config.json").is_file()
        assert (edir / "metrics.json").is_file()
        assert (edir / "fold_metrics.parquet").is_file()
        assert (edir / "oof_predictions.parquet").is_file()
        assert (edir / "test_predictions.parquet").is_file()
        assert (edir / "model" / "model_manifest.json").is_file()
        assert (edir / "model" / "model_artifacts").is_dir()
        assert (edir / "preprocessing").is_dir()
        assert (edir / "checkpoints").is_dir()
        assert (edir / "logs").is_dir()

    for wid in ("LOCAL_001", "KAGGLE_001"):
        wdir = run_dir / "workers" / wid
        assert (wdir / "worker_manifest.json").is_file()
        assert (wdir / "experiment_refs.json").is_file()
        assert not list(wdir.rglob("*.parquet"))
    assert (run_dir / "workers" / "KAGGLE_001" / "import_report.json").is_file()

    all_exp_ids = [exp_local_1.experiment_id, exp_local_2.experiment_id, exp_kaggle.experiment_id]
    aligned = align_experiment_predictions(
        orch.artifact_store, run_id, all_exp_ids, orch.problem_spec(run_id)
    )
    assert len(aligned.oof_matrices) == 3

    ensembles = orch.build_ensembles(
        run_id,
        experiment_ids=all_exp_ids,
        strategies=[EnsembleStrategy.MEAN, EnsembleStrategy.WEIGHTED, EnsembleStrategy.STACKING],
    )
    assert len(ensembles) == 3
    for ens in ensembles:
        ens_dir = run_dir / "ensembles" / ens.ensemble_id
        assert (ens_dir / "ensemble_manifest.json").is_file()
        assert (ens_dir / "blend_config.json").is_file()
        assert (ens_dir / "ensemble_metrics.json").is_file()
        assert (ens_dir / "oof_predictions.parquet").is_file()
        assert (ens_dir / "test_predictions.parquet").is_file()
        assert (ens_dir / "meta_model").is_dir()

    champion = orch.promote_best(run_id)
    assert (run_dir / "champion" / "champion_manifest.json").is_file()
    assert (run_dir / "champion" / "promotion_history.jsonl").is_file()
    assert champion.selected_score > 0.0

    sub_id, sub_dir, sub_report = orch.generate_submission(run_id)
    assert sub_report.is_valid is True
    assert (sub_dir / "submission.csv").is_file()
    assert (sub_dir / "submission_manifest.json").is_file()
    assert (sub_dir / "validation_report.json").is_file()
    assert (run_dir / "reports" / "run_summary.json").is_file()
    sub_df = pd.read_csv(sub_dir / "submission.csv")
    assert len(sub_df) == 40

    bundle_id, v_report = orch.create_and_verify_reproduction(run_id, submission_id=sub_id)
    bdir = run_dir / "reproduction" / bundle_id
    assert (bdir / "reproduction_manifest.json").is_file()
    assert (bdir / "reproduction_bundle.zip").is_file()
    assert (bdir / "verification_report.json").is_file()
    assert v_report.verified is True
