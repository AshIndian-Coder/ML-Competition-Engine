from __future__ import annotations

from typing import Any


class MLEngineError(Exception):
    exit_code: int = 1

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(MLEngineError):
    exit_code = 2


class DataValidationError(MLEngineError):
    exit_code = 3


class DataIntegrityError(DataValidationError):
    exit_code = 3


class LeakageDetectedError(MLEngineError):
    exit_code = 4


class SplitCompatibilityError(MLEngineError):
    exit_code = 5


class PreprocessingError(MLEngineError):
    exit_code = 6


class ModelAdapterError(MLEngineError):
    exit_code = 7


class OptionalDependencyError(ModelAdapterError):
    exit_code = 7


class SecurityViolationError(MLEngineError):
    exit_code = 8


class ArtifactError(MLEngineError):
    exit_code = 9


class ChecksumMismatchError(ArtifactError):
    exit_code = 9


class InvalidStateTransitionError(ArtifactError):
    exit_code = 9


class WorkerPackageError(MLEngineError):
    exit_code = 10


class EnsembleCompatibilityError(MLEngineError):
    exit_code = 11


class SubmissionValidationError(MLEngineError):
    exit_code = 12


class TimeBudgetExceededError(MLEngineError):
    exit_code = 13


class ComplianceViolationError(MLEngineError):
    exit_code = 14


class ReproductionVerificationError(MLEngineError):
    exit_code = 15


class ResourceExhaustedError(MLEngineError):
    exit_code = 16
