from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import DatasetManifest
from ml_engine.core.enums import DataModality, MetricDirection, TaskType
from ml_engine.core.exceptions import ConfigurationError

MINIMIZE_METRICS = {"log_loss", "rmse", "mae", "mse", "rmsle"}
MAXIMIZE_METRICS = {
    "roc_auc",
    "pr_auc",
    "accuracy",
    "f1",
    "f1_macro",
    "f1_weighted",
    "f1_micro",
    "roc_auc_ovr",
    "roc_auc_macro",
    "r2",
}


def resolve_metric_direction(metric_name: str) -> MetricDirection:
    normalized = metric_name.strip().lower()
    if normalized in MINIMIZE_METRICS:
        return MetricDirection.MINIMIZE
    if normalized in MAXIMIZE_METRICS:
        return MetricDirection.MAXIMIZE
    raise ConfigurationError(f"Unsupported competition metric: {metric_name}")


class ProblemSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    competition_id: str
    task_type: TaskType
    modality: DataModality
    metric: str
    metric_direction: MetricDirection
    id_column: str
    feature_columns: list[str]
    target_columns: list[str]
    class_ordering: list[str] = Field(default_factory=list)
    group_column: str | None = None
    time_column: str | None = None
    probabilities_required: bool = False

    def prediction_column_names(self) -> list[str]:
        if self.task_type == TaskType.REGRESSION:
            return ["pred"]
        if self.task_type == TaskType.MULTILABEL:
            return [f"prob_{col}" for col in self.target_columns]
        return [f"prob_{cls_name}" for cls_name in self.class_ordering]


def build_problem_spec(
    competition: CompetitionConfig,
    dataset_manifest: DatasetManifest,
) -> ProblemSpec:
    direction = resolve_metric_direction(competition.metric)
    feature_cols = [col.name for col in dataset_manifest.feature_schema]
    classes = dataset_manifest.target_info.classes if dataset_manifest.target_info else []
    probs_req = bool(
        competition.submission.probabilities
        or competition.metric.lower() in {"roc_auc", "pr_auc", "log_loss", "roc_auc_ovr", "roc_auc_macro"}
    )
    return ProblemSpec(
        competition_id=competition.competition_id,
        task_type=competition.task_type,
        modality=competition.modality,
        metric=competition.metric.lower(),
        metric_direction=direction,
        id_column=competition.id_column,
        feature_columns=feature_cols,
        target_columns=list(competition.target_columns),
        class_ordering=list(classes),
        group_column=competition.group_column,
        time_column=competition.time_column,
        probabilities_required=probs_req,
    )
