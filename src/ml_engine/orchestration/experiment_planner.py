from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

from ml_engine.core.config import EngineConfig
from ml_engine.core.enums import DataModality, WorkerPlatform

OPTIONAL_MODEL_PACKAGES: dict[str, str] = {
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "cnn_1d": "torch",
    "cnn": "torch",
    "resnet": "torchvision",
    "efficientnet": "torchvision",
}


def is_model_available(model_family: str) -> bool:
    req_pkg = OPTIONAL_MODEL_PACKAGES.get(model_family.lower())
    if req_pkg is None:
        return True
    return importlib.util.find_spec(req_pkg) is not None


@dataclass(frozen=True)
class ExperimentPlanItem:
    model_family: str
    priority: int
    target_worker_id: str
    target_platform: WorkerPlatform
    params: dict[str, Any]


class ExperimentPlanner:
    def __init__(self, engine_config: EngineConfig) -> None:
        self.engine_config = engine_config

    def build_plan(
        self,
        worker_targets: list[tuple[str, WorkerPlatform]] | None = None,
        require_installed_locally: bool = True,
    ) -> list[ExperimentPlanItem]:
        targets = worker_targets or [("LOCAL_001", WorkerPlatform.LOCAL)]
        configured = list(self.engine_config.competition.candidate_models)
        if not configured:
            modality = self.engine_config.competition.modality
            if modality == DataModality.TABULAR:
                configured = ["linear", "random_forest", "lightgbm", "xgboost"]
            elif modality == DataModality.TIMESERIES:
                configured = ["feature_based", "cnn_1d"]
            else:
                configured = ["cnn", "resnet"]

        items: list[ExperimentPlanItem] = []
        for idx, family in enumerate(configured):
            w_id, w_plat = targets[idx % len(targets)]
            if (
                require_installed_locally
                and w_plat == WorkerPlatform.LOCAL
                and not is_model_available(family)
            ):
                continue
            items.append(
                ExperimentPlanItem(
                    model_family=family,
                    priority=idx + 1,
                    target_worker_id=w_id,
                    target_platform=w_plat,
                    params={},
                )
            )
        return items
