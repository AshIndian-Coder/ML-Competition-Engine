from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from ml_engine.core.config import CompetitionOpsConfig
from ml_engine.core.exceptions import TimeBudgetExceededError


class TimeBudgetManager:
    def __init__(self, config: CompetitionOpsConfig) -> None:
        self.config = config
        self.deadline: datetime | None = (
            datetime.fromisoformat(config.deadline_utc.replace("Z", "+00:00")).astimezone(UTC)
            if config.deadline_utc
            else None
        )
        self.reserved_delta = timedelta(
            minutes=config.reserve_inference_minutes + config.reserve_submission_minutes
        )

    def remaining_training_seconds(self, now: datetime | None = None) -> float | None:
        if self.deadline is None:
            return None
        current = (now or datetime.now(UTC)).astimezone(UTC)
        training_cutoff = self.deadline - self.reserved_delta
        return (training_cutoff - current).total_seconds()

    def remaining_total_seconds(self, now: datetime | None = None) -> float | None:
        if self.deadline is None:
            return None
        current = (now or datetime.now(UTC)).astimezone(UTC)
        return (self.deadline - current).total_seconds()

    def assert_training_permitted(
        self,
        estimated_seconds: float = 0.0,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        rem = self.remaining_training_seconds(now=now)
        if rem is None:
            return {"deadline_configured": False, "permitted": True}
        if rem <= 0.0 or rem < estimated_seconds:
            raise TimeBudgetExceededError(
                f"Insufficient training time budget ({rem:.1f}s remaining, {estimated_seconds:.1f}s required before reserved inference/submission window)"
            )
        return {
            "deadline_configured": True,
            "permitted": True,
            "remaining_training_seconds": round(rem, 2),
        }
