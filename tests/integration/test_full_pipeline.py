from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_full_cli_multi_worker_competition_workflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    shutil.copytree(REPO_ROOT / "requirements", tmp_path / "requirements")

    assert cli_main(["env-info", "--root-dir", str(tmp_path)]) == 0
    _ = capsys.readouterr()

    assert cli_main(["validate-config", "-c", str(cfg_path)]) == 0
    _ = capsys.readouterr()

    assert cli_main(["inspect-dataset", "-c", str(cfg_path), "--root-dir", str(tmp_path)]) == 0
    _ = capsys.readouterr()

    assert (
        cli_main(["init-run", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)])
        == 0
    )
    _ = capsys.readouterr()

    assert cli_main(["eda", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)]) == 0
    _ = capsys.readouterr()

    assert (
        cli_main(
            ["train-baseline", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "train-local",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "-m",
                "random_forest",
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "worker-export",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "-m",
                "lightgbm",
                "--worker-id",
                "KAGGLE_001",
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    export_out = json.loads(capsys.readouterr().out)
    pkg_dir = Path(export_out["package_dir"])
    pkg_id = export_out["package_id"]

    incoming_out = tmp_path / "kaggle_out" / pkg_id
    assert (
        cli_main(
            [
                "worker-run",
                "--package-dir",
                str(pkg_dir),
                "--data-dir",
                str(tmp_path / "data" / "raw"),
                "--output-dir",
                str(incoming_out),
                "--worker-id",
                "KAGGLE_001",
                "--platform",
                "kaggle",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "worker-import",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--package-path",
                str(incoming_out),
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "compare-experiments",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "evaluate-ensemble",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--strategy",
                "weighted",
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            ["select-champion", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            ["inspect-champion", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(["predict", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)]) == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            ["build-submission", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)]
        )
        == 0
    )
    sub_out = json.loads(capsys.readouterr().out)
    sub_id = sub_out["submission_id"]
    sub_csv = sub_out["submission_csv"]

    assert (
        cli_main(
            [
                "validate-submission",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--submission-csv",
                sub_csv,
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "record-upload",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--submission-id",
                sub_id,
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "record-leaderboard",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--submission-id",
                sub_id,
                "--public-score",
                "0.875",
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "build-reproduction",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--submission-id",
                sub_id,
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    repro_out = json.loads(capsys.readouterr().out)
    bundle_id = repro_out["bundle_id"]

    assert (
        cli_main(
            [
                "verify-reproduction",
                "-c",
                str(cfg_path),
                "--run-id",
                "RUN_CLI_01",
                "--bundle-id",
                bundle_id,
                "--root-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["verified"] is True

    assert (
        cli_main(
            ["inspect-artifacts", "-c", str(cfg_path), "--run-id", "RUN_CLI_01", "--root-dir", str(tmp_path)]
        )
        == 0
    )
