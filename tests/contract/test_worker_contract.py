from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.contracts import InputSpec
from ml_engine.core.enums import DataModality, WorkerPlatform
from ml_engine.core.exceptions import SecurityViolationError, WorkerPackageError
from ml_engine.orchestration.competition import CompetitionOrchestrator
from ml_engine.workers.protocol import (
    OUTGOING_REQUIRED_PATHS,
    safe_extract_zip,
    verify_input_spec_portability,
    write_checksums_file,
)


@pytest.mark.contract
def test_worker_package_portability_traversal_and_unknown_experiment_rejection(tmp_path: Path) -> None:
    bad_spec = InputSpec(
        competition_id="demo",
        modality=DataModality.TABULAR,
        logical_files={"train": "/home/user/local_only/train.csv"},
        id_column="id",
        target_columns=["target"],
    )
    with pytest.raises(WorkerPackageError):
        verify_input_spec_portability(bad_spec)

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.txt", "malicious")
    with pytest.raises(SecurityViolationError):
        safe_extract_zip(evil_zip, tmp_path / "extracted")

    cfg_path = create_binary_tabular_fixture(tmp_path)
    orch = CompetitionOrchestrator(resolve_engine_config(cfg_path), root_dir=tmp_path)
    run_m = orch.initialize_competition_run()
    rid = run_m.run_id
    _, _, out_pkg = orch.coordinator().assign_and_export(rid, "linear", "KAGGLE_001", WorkerPlatform.KAGGLE)
    for rel in OUTGOING_REQUIRED_PATHS:
        assert (out_pkg / rel).exists()

    input_spec_raw = json.loads((out_pkg / "input_spec.json").read_text(encoding="utf-8"))
    for path_val in input_spec_raw["logical_files"].values():
        assert not str(path_val).startswith("/")

    test_ids = orch.load_bundle().test_df["id"].astype(str).tolist()
    with pytest.raises(WorkerPackageError):
        orch.coordinator().collect_worker_result(
            rid, out_pkg, orch.engine_config.competition, test_ids, strict=True
        )

    fake_in = tmp_path / "fake_incoming" / "PKG_UNKNOWN"
    (fake_in / "predictions").mkdir(parents=True)
    (fake_in / "worker_manifest.json").write_text(
        json.dumps(
            {
                "package_id": "PKG_UNKNOWN",
                "direction": "incoming",
                "worker_id": "KAGGLE_999",
                "platform": "kaggle",
                "run_id": rid,
                "experiment_ids": ["EXP_NEVER_PLANNED"],
                "dataset_hash": run_m.dataset_hash,
                "split_hash": run_m.split_hash,
                "code_version": "pkg:1.3.0",
            }
        ),
        encoding="utf-8",
    )
    (fake_in / "experiment_config.json").write_text("{}", encoding="utf-8")
    (fake_in / "environment.json").write_text("{}", encoding="utf-8")
    (fake_in / "metrics.json").write_text('{"selected_score": 0.5}', encoding="utf-8")
    (out_pkg / "fold_assignments.parquet").read_bytes()
    import pandas as pd

    pd.DataFrame({"sample_id": ["TR_0000"], "fold": [0], "prob_0": [0.5], "prob_1": [0.5]}).to_parquet(
        fake_in / "predictions" / "oof_predictions.parquet", index=False
    )
    pd.DataFrame(
        {"sample_id": test_ids, "row_order": range(len(test_ids)), "prob_0": 0.5, "prob_1": 0.5}
    ).to_parquet(fake_in / "predictions" / "test_predictions.parquet", index=False)
    write_checksums_file(fake_in)
    with pytest.raises(WorkerPackageError):
        orch.coordinator().collect_worker_result(
            rid, fake_in, orch.engine_config.competition, test_ids, strict=True
        )
