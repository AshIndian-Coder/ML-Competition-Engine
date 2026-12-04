from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.exceptions import ReproductionVerificationError, SecurityViolationError
from ml_engine.orchestration.competition import CompetitionOrchestrator
from ml_engine.reproduction.bundle import _assert_not_secret, create_reproduction_bundle
from ml_engine.reproduction.verifier import verify_reproduction_bundle


@pytest.mark.unit
def test_reproduction_secret_guard_and_tamper_detection(tmp_path: Path) -> None:
    with pytest.raises(SecurityViolationError):
        _assert_not_secret("config/.env.production")
    with pytest.raises(SecurityViolationError):
        _assert_not_secret("auth/kaggle.json")

    cfg_path = create_binary_tabular_fixture(tmp_path)
    orch = CompetitionOrchestrator(resolve_engine_config(cfg_path), root_dir=tmp_path)
    run_m = orch.initialize_competition_run(run_id="RUN_REP_UNIT")
    rid = run_m.run_id
    orch.run_candidate_experiment(rid, "linear")
    orch.promote_best(rid)
    sub_id, _, _ = orch.generate_submission(rid)

    bundle_id, bdir, _ = create_reproduction_bundle(
        orch.artifact_store, rid, submission_id=sub_id, root_dir=tmp_path
    )
    ok_report = verify_reproduction_bundle(
        orch.artifact_store, rid, bundle_id, orch.load_bundle(), orch.engine_config.competition, tmp_path
    )
    assert ok_report.verified is True

    zip_path = bdir / "reproduction_bundle.zip"
    tampered_zip = tmp_path / "tampered.zip"
    with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(tampered_zip, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "run/run_manifest.json":
                data = data + b"\n"
            zout.writestr(item, data)
    zip_path.write_bytes(tampered_zip.read_bytes())

    with pytest.raises(ReproductionVerificationError):
        verify_reproduction_bundle(
            orch.artifact_store,
            rid,
            bundle_id,
            orch.load_bundle(),
            orch.engine_config.competition,
            tmp_path,
            strict=True,
        )
