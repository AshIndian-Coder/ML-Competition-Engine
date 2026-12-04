from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputClassifier

from ml_engine.core.contracts import (
    BlendConfig,
    EnsembleManifest,
    generate_id,
    sha256_file,
)
from ml_engine.core.enums import EnsembleStrategy, MetricDirection, TaskType
from ml_engine.ensemble.alignment import align_experiment_predictions
from ml_engine.evaluation.evaluator import evaluate_cv_predictions
from ml_engine.evaluation.metrics import compute_metric
from ml_engine.evaluation.oof import build_oof_dataframe, build_test_prediction_dataframe
from ml_engine.models.base import align_proba_columns, encode_targets
from ml_engine.problem.spec import ProblemSpec
from ml_engine.runtime.environment import detect_code_version
from ml_engine.tracking.artifact_store import ArtifactStore, atomic_write_json


def _normalize_probabilities(mat: np.ndarray, task_type: TaskType) -> np.ndarray:
    if task_type in {TaskType.BINARY, TaskType.MULTICLASS}:
        clipped = np.clip(mat, 1e-12, 1.0 - 1e-12)
        return clipped / np.maximum(clipped.sum(axis=1, keepdims=True), 1e-12)
    if task_type == TaskType.MULTILABEL:
        return np.clip(mat, 1e-12, 1.0 - 1e-12)
    return mat


def _weighted_sum(matrices: list[np.ndarray], weights: list[float], task_type: TaskType) -> np.ndarray:
    acc = np.zeros_like(matrices[0], dtype=np.float64)
    for w, m in zip(weights, matrices, strict=True):
        acc += float(w) * m
    return _normalize_probabilities(acc, task_type)


def _optimize_simplex_weights(
    oof_matrices: list[np.ndarray],
    y_true: np.ndarray,
    problem: ProblemSpec,
) -> list[float]:
    k = len(oof_matrices)
    init = np.full(k, 1.0 / k, dtype=np.float64)

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        total = float(w.sum())
        w = w / total if total > 1e-12 else init
        blended = _weighted_sum(oof_matrices, w.tolist(), problem.task_type)
        pred_input = blended.reshape(-1) if problem.task_type == TaskType.REGRESSION else blended
        score = compute_metric(
            problem.metric,
            y_true,
            pred_input,
            problem.task_type,
            problem.class_ordering,
        )
        return -score if problem.metric_direction == MetricDirection.MAXIMIZE else score

    res = minimize(
        loss_fn,
        init,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}],
        options={"maxiter": 100},
    )
    opt_w = np.maximum(res.x, 0.0)
    opt_w = opt_w / np.maximum(opt_w.sum(), 1e-12)
    return [round(float(v), 6) for v in opt_w.tolist()]


def _rank_average_matrices(matrices: list[np.ndarray], task_type: TaskType) -> np.ndarray:
    ranked_list: list[np.ndarray] = []
    for mat in matrices:
        r_mat = np.zeros_like(mat, dtype=np.float64)
        for col_idx in range(mat.shape[1]):
            r_mat[:, col_idx] = rankdata(mat[:, col_idx]) / float(len(mat))
        ranked_list.append(r_mat)
    avg = np.mean(np.stack(ranked_list, axis=0), axis=0)
    return _normalize_probabilities(avg, task_type)


def _stack_predictions(
    oof_matrices: list[np.ndarray],
    test_matrices: list[np.ndarray],
    oof_folds: np.ndarray,
    y_true: np.ndarray,
    problem: ProblemSpec,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, Any]:
    x_oof = np.hstack(oof_matrices)
    x_test = np.hstack(test_matrices)
    n_samples = x_oof.shape[0]
    n_cols = oof_matrices[0].shape[1]
    meta_oof = np.zeros((n_samples, n_cols), dtype=np.float64)
    meta_test = np.zeros((x_test.shape[0], n_cols), dtype=np.float64)
    unique_folds = sorted(set(int(f) for f in oof_folds.tolist()))

    def make_meta() -> Any:
        if problem.task_type == TaskType.REGRESSION:
            return Ridge(alpha=1.0, random_state=seed)
        if problem.task_type == TaskType.MULTILABEL:
            return MultiOutputClassifier(LogisticRegression(C=1.0, max_iter=300, random_state=seed))
        return LogisticRegression(C=1.0, max_iter=300, random_state=seed)

    y_enc = encode_targets(y_true, problem.task_type, problem.class_ordering)
    fold_metas: list[Any] = []
    for f_val in unique_folds:
        va_mask = oof_folds == f_val
        tr_mask = ~va_mask
        meta = make_meta()
        meta.fit(x_oof[tr_mask], y_enc[tr_mask])
        fold_metas.append(meta)
        if problem.task_type == TaskType.REGRESSION:
            meta_oof[va_mask, 0] = meta.predict(x_oof[va_mask]).reshape(-1)
            meta_test[:, 0] += meta.predict(x_test).reshape(-1) / float(len(unique_folds))
        elif problem.task_type == TaskType.MULTILABEL:
            va_raw = meta.predict_proba(x_oof[va_mask])
            te_raw = meta.predict_proba(x_test)
            meta_oof[va_mask] = np.column_stack([np.asarray(p)[:, 1] for p in va_raw])
            meta_test += np.column_stack([np.asarray(p)[:, 1] for p in te_raw]) / float(len(unique_folds))
        else:
            learned = [int(c) for c in meta.classes_]
            meta_oof[va_mask] = align_proba_columns(
                meta.predict_proba(x_oof[va_mask]), learned, len(problem.class_ordering)
            )
            meta_test += align_proba_columns(
                meta.predict_proba(x_test), learned, len(problem.class_ordering)
            ) / float(len(unique_folds))

    return (
        _normalize_probabilities(meta_oof, problem.task_type),
        _normalize_probabilities(meta_test, problem.task_type),
        fold_metas,
    )


def build_ensemble_candidate(
    artifact_store: ArtifactStore,
    run_id: str,
    experiment_ids: list[str],
    train_df: pd.DataFrame,
    problem: ProblemSpec,
    strategy: EnsembleStrategy = EnsembleStrategy.WEIGHTED,
    ensemble_id: str | None = None,
    seed: int = 42,
) -> EnsembleManifest:
    aligned = align_experiment_predictions(artifact_store, run_id, experiment_ids, problem)
    ens_id = ensemble_id or generate_id("ENS")

    id_to_idx = {str(sid): i for i, sid in enumerate(train_df[problem.id_column].astype(str).tolist())}
    positions = [id_to_idx[sid] for sid in aligned.oof_sample_ids]
    y_true = (
        train_df[problem.target_columns[0]].iloc[positions].to_numpy()
        if len(problem.target_columns) == 1
        else train_df[problem.target_columns].iloc[positions].to_numpy()
    )

    k = len(aligned.experiment_ids)
    meta_model_obj: Any = None
    meta_settings: dict[str, Any] = {}

    if strategy == EnsembleStrategy.MEAN:
        weights = [round(1.0 / k, 6)] * k
        oof_mat = _weighted_sum(aligned.oof_matrices, weights, problem.task_type)
        test_mat = _weighted_sum(aligned.test_matrices, weights, problem.task_type)
    elif strategy == EnsembleStrategy.WEIGHTED:
        weights = _optimize_simplex_weights(aligned.oof_matrices, y_true, problem)
        oof_mat = _weighted_sum(aligned.oof_matrices, weights, problem.task_type)
        test_mat = _weighted_sum(aligned.test_matrices, weights, problem.task_type)
    elif strategy == EnsembleStrategy.RANK_AVERAGE:
        weights = [round(1.0 / k, 6)] * k
        oof_mat = _rank_average_matrices(aligned.oof_matrices, problem.task_type)
        test_mat = _rank_average_matrices(aligned.test_matrices, problem.task_type)
    elif strategy == EnsembleStrategy.STACKING:
        weights = [round(1.0 / k, 6)] * k
        oof_mat, test_mat, meta_model_obj = _stack_predictions(
            aligned.oof_matrices,
            aligned.test_matrices,
            aligned.oof_folds,
            y_true,
            problem,
            seed=seed,
        )
        meta_settings = {"meta_estimator": type(meta_model_obj).__name__, "seed": seed}
    else:
        raise ValueError(f"Unsupported ensemble strategy: {strategy}")

    oof_df = build_oof_dataframe(aligned.oof_sample_ids, aligned.oof_folds, oof_mat, problem)
    test_df = build_test_prediction_dataframe(aligned.test_sample_ids, test_mat, problem)
    eval_summary = evaluate_cv_predictions(oof_df, train_df, problem)

    manifest = EnsembleManifest(
        ensemble_id=ens_id,
        run_id=run_id,
        input_experiment_ids=aligned.experiment_ids,
        input_model_types=aligned.model_families,
        validation_compatible=True,
        dataset_hash=aligned.dataset_hash,
        split_hash=aligned.split_hash,
        class_ordering=problem.class_ordering,
        method=strategy,
        code_version=detect_code_version(),
        selected_metric=problem.metric,
        selected_score=eval_summary.selected_score,
    )
    blend_cfg = BlendConfig(
        ensemble_id=ens_id,
        included_models=aligned.experiment_ids,
        weights=weights,
        averaging_strategy=strategy,
        meta_model_settings=meta_settings,
        validation_methodology="oof_cv",
    )
    edir = artifact_store.save_ensemble(
        run_id=run_id,
        manifest=manifest,
        blend_config=blend_cfg,
        metrics_payload=eval_summary.to_metrics_json(),
        oof_df=oof_df,
        test_df=test_df,
    )
    if meta_model_obj is not None:
        meta_file = edir / "meta_model" / "meta_model.joblib"
        joblib.dump(meta_model_obj, meta_file)
        atomic_write_json(
            edir / "meta_model" / "meta_model_manifest.json",
            {
                "ensemble_id": ens_id,
                "filename": "meta_model.joblib",
                "sha256": sha256_file(meta_file),
            },
        )
    return manifest
