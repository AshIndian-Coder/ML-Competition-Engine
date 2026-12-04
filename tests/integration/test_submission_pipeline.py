from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.enums import ChampionSourceType
from ml_engine.core.exceptions import ArtifactError, SubmissionValidationError
from ml_engine.orchestration.competition import CompetitionOrchestrator
from ml_engine.submission.builder import build_and_record_submission


@pytest.mark.integration
def test_submission_immutability_and_rejected_submission_preservation(tmp_path: Path) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    orch = CompetitionOrchestrator(resolve_engine_config(cfg_path), root_dir=tmp_path)
    run_m = orch.initialize_competition_run()
    rid = run_m.run_id
    exp = orch.run_candidate_experiment(rid, "linear")
    orch.promote_best(rid)

    sub_1, sdir_1, rep_1 = orch.generate_submission(rid, submission_id="SUB_VALID_001")
    assert rep_1.is_valid is True
    assert (sdir_1 / "submission.csv").exists()
    assert (sdir_1 / "submission_manifest.json").exists()
    assert (sdir_1 / "validation_report.json").exists()

    with pytest.raises(ArtifactError):
        orch.generate_submission(rid, submission_id="SUB_VALID_001")

    exp_pred_path = orch.artifact_store.experiment_dir(rid, exp.experiment_id) / "test_predictions.parquet"
    corrupted_preds = pd.read_parquet(exp_pred_path)
    corrupted_preds.loc[0, "prob_1"] = np.nan
    corrupted_preds.to_parquet(exp_pred_path, index=False)

    bundle = orch.load_bundle()
    test_ids = bundle.test_df["id"].astype(str).tolist()
    with pytest.raises(SubmissionValidationError):
        build_and_record_submission(
            artifact_store=orch.artifact_store,
            run_id=rid,
            competition=orch.engine_config.competition,
            problem=orch.problem_spec(rid),
            expected_test_ids=test_ids,
            sample_submission_df=bundle.sample_submission_df,
            source_type=ChampionSourceType.EXPERIMENT,
            source_id=exp.experiment_id,
            submission_id="SUB_REJECTED_002",
            strict=True,
        )

    rej_dir = orch.artifact_store.submission_dir(rid, "SUB_REJECTED_002")
    assert (rej_dir / "validation_report.json").exists()
    assert (sdir_1 / "submission.csv").exists()
