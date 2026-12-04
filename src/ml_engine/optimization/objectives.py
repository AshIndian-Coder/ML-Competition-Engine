from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd

from ml_engine.core.config import EngineConfig, SearchSpaceConfig
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.problem.spec import ProblemSpec
from ml_engine.training.cross_validation import run_cross_validation


def suggest_params_from_space(trial: optuna.Trial, search_space: SearchSpaceConfig) -> dict[str, Any]:
    suggested: dict[str, Any] = {}
    for name, spec in search_space.parameters.items():
        ptype = spec.type.lower()
        if ptype == "int":
            low_i = int(spec.low if spec.low is not None else 1)
            high_i = int(spec.high if spec.high is not None else 10)
            step_i = int(spec.step) if spec.step is not None else 1
            suggested[name] = trial.suggest_int(name, low_i, high_i, step=step_i, log=spec.log)
        elif ptype == "float":
            low_f = float(spec.low if spec.low is not None else 0.0)
            high_f = float(spec.high if spec.high is not None else 1.0)
            suggested[name] = trial.suggest_float(name, low_f, high_f, log=spec.log)
        elif ptype == "categorical":
            suggested[name] = trial.suggest_categorical(name, spec.choices)
    return suggested


def build_cv_objective(
    bundle: LoadedDatasetBundle,
    problem: ProblemSpec,
    engine_config: EngineConfig,
    fold_assignments: pd.DataFrame,
    fold_pairs: list[tuple[np.ndarray, np.ndarray]],
    model_family: str,
    search_space: SearchSpaceConfig,
    base_params: dict[str, Any] | None = None,
) -> Callable[[optuna.Trial], float]:
    base = dict(base_params or {})

    def objective(trial: optuna.Trial) -> float:
        params = dict(base)
        params.update(suggest_params_from_space(trial, search_space))
        cv_res = run_cross_validation(
            experiment_id=f"OPT_TRIAL_{trial.number}",
            bundle=bundle,
            problem=problem,
            engine_config=engine_config,
            fold_assignments=fold_assignments,
            fold_pairs=fold_pairs,
            model_family=model_family,
            model_params=params,
            experiment_dir=None,
            resume_from_checkpoints=False,
        )
        return float(cv_res.evaluation.selected_score)

    return objective
