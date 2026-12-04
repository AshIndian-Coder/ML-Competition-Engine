from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from ml_engine.core.config import EngineConfig, SearchSpaceConfig
from ml_engine.core.enums import MetricDirection
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.optimization.objectives import build_cv_objective
from ml_engine.problem.spec import ProblemSpec
from ml_engine.tracking.artifact_store import atomic_write_json


@dataclass
class OptimizationResult:
    model_family: str
    best_score: float
    best_params: dict[str, Any]
    trials_completed: int


def run_optuna_study(
    bundle: LoadedDatasetBundle,
    problem: ProblemSpec,
    engine_config: EngineConfig,
    fold_assignments: pd.DataFrame,
    fold_pairs: list[tuple[np.ndarray, np.ndarray]],
    model_family: str,
    search_space: SearchSpaceConfig,
    n_trials: int | None = None,
    timeout_seconds: int | None = None,
    output_path: Path | None = None,
) -> OptimizationResult:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    direction = "maximize" if problem.metric_direction == MetricDirection.MAXIMIZE else "minimize"
    sampler = optuna.samplers.TPESampler(seed=engine_config.seed)
    study = optuna.create_study(direction=direction, sampler=sampler)
    objective = build_cv_objective(
        bundle=bundle,
        problem=problem,
        engine_config=engine_config,
        fold_assignments=fold_assignments,
        fold_pairs=fold_pairs,
        model_family=model_family,
        search_space=search_space,
    )
    trials = n_trials or engine_config.optimization.n_trials
    timeout = timeout_seconds or engine_config.optimization.timeout_seconds
    study.optimize(objective, n_trials=trials, timeout=timeout)

    result = OptimizationResult(
        model_family=model_family,
        best_score=float(study.best_value),
        best_params=dict(study.best_params),
        trials_completed=len(study.trials),
    )
    if output_path is not None:
        atomic_write_json(
            output_path,
            {
                "model_family": result.model_family,
                "best_score": result.best_score,
                "best_params": result.best_params,
                "trials_completed": result.trials_completed,
            },
        )
    return result
