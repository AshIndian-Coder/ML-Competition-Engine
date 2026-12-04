from __future__ import annotations

from pathlib import Path

import pytest
from tests.fixtures.synthetic_tabular import create_binary_tabular_fixture

from ml_engine.core.config import resolve_engine_config
from ml_engine.core.enums import EnsembleStrategy
from ml_engine.core.exceptions import EnsembleCompatibilityError
from ml_engine.ensemble.alignment import align_experiment_predictions
from ml_engine.orchestration.competition import CompetitionOrchestrator


@pytest.mark.unit
def test_ensemble_strategies_alignment_and_rollback(tmp_path: Path) -> None:
    cfg_path = create_binary_tabular_fixture(tmp_path)
    orch = CompetitionOrchestrator(resolve_engine_config(cfg_path), root_dir=tmp_path)
    run_m = orch.initialize_competition_run(run_id="RUN_ENS")
    rid = run_m.run_id

    e1 = orch.run_candidate_experiment(rid, "linear")
    e2 = orch.run_candidate_experiment(rid, "random_forest", {"n_estimators": 30})
    champ1 = orch.promote_best(rid)
    assert champ1.source_id in {e1.experiment_id, e2.experiment_id}

    built = orch.build_ensembles(
        rid,
        experiment_ids=[e1.experiment_id, e2.experiment_id],
        strategies=[
            EnsembleStrategy.MEAN,
            EnsembleStrategy.WEIGHTED,
            EnsembleStrategy.RANK_AVERAGE,
            EnsembleStrategy.STACKING,
        ],
    )
    assert len(built) == 4

    orch.artifact_store.promote_champion(
        run_id=rid,
        source_type=champ1.source_type,
        source_id=e1.experiment_id if champ1.source_id != e1.experiment_id else e2.experiment_id,
        selected_metric=champ1.selected_metric,
        metric_direction=champ1.metric_direction,
        selected_score=champ1.selected_score,
        validation_metrics=champ1.validation_metrics,
        artifact_refs=champ1.artifact_refs,
        rationale="Second promotion for rollback test",
    )
    rolled_back = orch.artifact_store.rollback_champion(rid)
    assert rolled_back.source_id == champ1.source_id

    m_bad = orch.artifact_store.load_experiment_manifest(rid, e2.experiment_id)
    m_bad.split_hash = "mismatched_split_hash"
    orch.artifact_store.update_experiment_manifest(rid, m_bad)
    with pytest.raises(EnsembleCompatibilityError):
        align_experiment_predictions(
            orch.artifact_store, rid, [e1.experiment_id, e2.experiment_id], orch.problem_spec(rid)
        )
