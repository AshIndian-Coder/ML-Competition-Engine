from __future__ import annotations

from pathlib import Path

import pytest

from ml_engine.core.enums import (
    DataModality,
    MetricDirection,
    RunStatus,
    TaskType,
    ValidationStrategyType,
)
from ml_engine.core.exceptions import ArtifactError, InvalidStateTransitionError
from ml_engine.tracking.artifact_store import ArtifactStore


@pytest.mark.contract
def test_artifact_store_state_transitions_and_identifier_safety(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    manifest = store.initialize_run(
        competition_id="c1",
        config_hash="cfg_h",
        code_version="pkg:1.3.0",
        dependency_lock_hash="lock_h",
        validation_strategy=ValidationStrategyType.KFOLD,
        selected_metric="rmse",
        metric_direction=MetricDirection.MINIMIZE,
        task_type=TaskType.REGRESSION,
        modality=DataModality.TABULAR,
        run_id="RUN_CONTRACT_1",
    )
    assert manifest.status == RunStatus.INITIALIZED

    with pytest.raises(InvalidStateTransitionError):
        store.transition_run_status("RUN_CONTRACT_1", RunStatus.COMPLETED)

    store.transition_run_status("RUN_CONTRACT_1", RunStatus.ARCHIVED)
    with pytest.raises(InvalidStateTransitionError):
        store.transition_run_status("RUN_CONTRACT_1", RunStatus.RUNNING)

    with pytest.raises(ArtifactError):
        store.run_dir("../escape_attempt")
