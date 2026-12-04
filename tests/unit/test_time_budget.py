from __future__ import annotations

from datetime import UTC, datetime

import pytest

from ml_engine.competition_ops.time_budget import TimeBudgetManager
from ml_engine.core.config import CompetitionOpsConfig
from ml_engine.core.exceptions import TimeBudgetExceededError


@pytest.mark.unit
def test_time_budget_reserves_inference_and_submission_window() -> None:
    cfg = CompetitionOpsConfig(
        deadline_utc="2026-12-01T12:00:00Z",
        reserve_inference_minutes=30,
        reserve_submission_minutes=15,
    )
    mgr = TimeBudgetManager(cfg)
    plenty = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    status = mgr.assert_training_permitted(estimated_seconds=600.0, now=plenty)
    assert status["permitted"] is True
    assert status["remaining_training_seconds"] == 4500.0

    inside_reserved_window = datetime(2026, 12, 1, 11, 20, 0, tzinfo=UTC)
    with pytest.raises(TimeBudgetExceededError):
        mgr.assert_training_permitted(estimated_seconds=60.0, now=inside_reserved_window)
