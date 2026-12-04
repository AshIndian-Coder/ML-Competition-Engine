from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.enums import ChampionSourceType, EnsembleStrategy
from ml_engine.orchestration.competition import CompetitionOrchestrator


@pytest.mark.integration
def test_reproduction_pipeline_for_stacked_ensemble_champion(tmp_path: Path) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    orch = CompetitionOrchestrator(resolve_engine_config(cfg_path), root_dir=tmp_path)
    run_m = orch.initialize_competition_run()
    rid = run_m.run_id

    e1 = orch.run_candidate_experiment(rid, "linear")
    e2 = orch.run_candidate_experiment(rid, "random_forest", {"n_estimators": 25})
    stacked = orch.build_ensembles(
        rid,
        experiment_ids=[e1.experiment_id, e2.experiment_id],
        strategies=[EnsembleStrategy.STACKING],
    )[0]

    orch.artifact_store.promote_champion(
        run_id=rid,
        source_type=ChampionSourceType.ENSEMBLE,
        source_id=stacked.ensemble_id,
        selected_metric=stacked.selected_metric,
        metric_direction=run_m.metric_direction,
        selected_score=stacked.selected_score,
        validation_metrics={stacked.selected_metric: stacked.selected_score},
        artifact_refs={
            "oof_predictions": f"ensembles/{stacked.ensemble_id}/oof_predictions.parquet",
            "test_predictions": f"ensembles/{stacked.ensemble_id}/test_predictions.parquet",
            "config": f"ensembles/{stacked.ensemble_id}/blend_config.json",
        },
        rationale="Promote stacking ensemble for reproduction pipeline test",
    )
    sub_id, _, _ = orch.generate_submission(rid)
    bundle_id, v_report = orch.create_and_verify_reproduction(rid, submission_id=sub_id)
    assert bundle_id.startswith("REPRO_")
    assert v_report.verified is True
    assert v_report.max_test_abs_diff < 1e-6
