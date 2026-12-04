from __future__ import annotations

from dataclasses import dataclass

from ml_engine.core.config import CompetitionOpsConfig


@dataclass(frozen=True)
class CompetitionRules:
    max_daily_submissions: int
    allow_external_data: bool
    allow_pretrained_weights: bool
    permitted_sources: tuple[str, ...]
    reserve_inference_minutes: int
    reserve_submission_minutes: int

    @classmethod
    def from_config(cls, config: CompetitionOpsConfig) -> CompetitionRules:
        return cls(
            max_daily_submissions=config.max_daily_submissions,
            allow_external_data=config.allow_external_data,
            allow_pretrained_weights=config.allow_pretrained_weights,
            permitted_sources=tuple(config.permitted_sources),
            reserve_inference_minutes=config.reserve_inference_minutes,
            reserve_submission_minutes=config.reserve_submission_minutes,
        )
