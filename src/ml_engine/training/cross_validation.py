from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.core.config import EngineConfig
from ml_engine.core.contracts import ModelArtifactFile, ModelManifest
from ml_engine.core.enums import DataModality, TaskType
from ml_engine.core.exceptions import DataValidationError
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.evaluation.evaluator import EvaluationSummary, evaluate_cv_predictions
from ml_engine.evaluation.oof import (
    build_oof_dataframe,
    build_test_prediction_dataframe,
    validate_oof_predictions,
    validate_test_predictions,
)
from ml_engine.features.factory_doctor import FactoryDoctorFeatureExtractor
from ml_engine.features.tabular import TabularFeatureEngineer
from ml_engine.features.timeseries import TimeSeriesFeatureExtractor
from ml_engine.models.registry import create_model_adapter
from ml_engine.preprocessing.tabular import TabularPreprocessor
from ml_engine.preprocessing.timeseries import TimeSeriesPreprocessor
from ml_engine.preprocessing.vision import VisionPreprocessor
from ml_engine.problem.spec import ProblemSpec
from ml_engine.tracking.artifact_store import atomic_write_json
from ml_engine.training.checkpointing import CheckpointManager
from ml_engine.validation.leakage_checks import verify_preprocessor_fold_scope


@dataclass
class CVRunResult:
    oof_df: pd.DataFrame
    test_pred_df: pd.DataFrame
    evaluation: EvaluationSummary
    model_manifest: ModelManifest | None


FACTORY_DOCTOR_FEATURE_MODELS = {"feature_based", "catboost", "lightgbm", "xgboost", "random_forest"}


def _extract_target_array(df: pd.DataFrame, problem: ProblemSpec) -> np.ndarray:
    if len(problem.target_columns) == 1:
        return df[problem.target_columns[0]].to_numpy()
    return df[problem.target_columns].to_numpy()


def prepare_fold_inputs(
    bundle: LoadedDatasetBundle,
    problem: ProblemSpec,
    engine_config: EngineConfig,
    model_family: str,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    save_dir: Path | None = None,
    fold_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    modality = problem.modality
    prep_cfg = engine_config.preprocessing
    feat_cfg = engine_config.features

    if modality == DataModality.TABULAR:
        tr_df = bundle.train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = bundle.train_df.iloc[va_idx].reset_index(drop=True)
        te_df = bundle.test_df.reset_index(drop=True)

        fe = TabularFeatureEngineer(config=feat_cfg, feature_columns=problem.feature_columns)
        tr_feat = fe.fit_transform(tr_df)
        va_feat = fe.transform(va_df)
        te_feat = fe.transform(te_df)

        prep = TabularPreprocessor(config=prep_cfg, feature_columns=list(tr_feat.columns))
        x_tr = prep.fit_transform(tr_feat, is_train=True)
        verify_preprocessor_fold_scope(prep.fitted_sample_count, len(tr_idx))
        x_va = prep.transform(va_feat, is_train=False)
        x_te = prep.transform(te_feat, is_train=False)
        if save_dir is not None:
            fe.save(save_dir, name=f"fold_{fold_idx}_fe")
            prep.save(save_dir, name=f"fold_{fold_idx}_prep")
        return x_tr, x_va, x_te

    if modality == DataModality.TIMESERIES:
        if bundle.train_arrays is not None and bundle.test_arrays is not None:
            tr_sig = bundle.train_arrays[tr_idx]
            va_sig = bundle.train_arrays[va_idx]
            te_sig = bundle.test_arrays
            use_factory_doctor_features = (
                feat_cfg.timeseries_feature_profile == "factory_doctor_vibration"
                and model_family in FACTORY_DOCTOR_FEATURE_MODELS
            )
            if model_family == "feature_based" or use_factory_doctor_features:
                if feat_cfg.timeseries_feature_profile == "factory_doctor_vibration":
                    bearings = bundle.auxiliary_tables.get("bearings")
                    ts_fe = FactoryDoctorFeatureExtractor()
                    tr_ts_df = ts_fe.fit_transform(
                        tr_sig, bundle.train_df.iloc[tr_idx], bearings
                    )
                    va_ts_df = ts_fe.transform(va_sig, bundle.train_df.iloc[va_idx], bearings)
                    te_ts_df = ts_fe.transform(te_sig, bundle.test_df, bearings)
                else:
                    ts_fe = TimeSeriesFeatureExtractor(config=feat_cfg)
                    tr_ts_df = ts_fe.fit_transform(tr_sig)
                    va_ts_df = ts_fe.transform(va_sig)
                    te_ts_df = ts_fe.transform(te_sig)
                prep_ts_tab = TabularPreprocessor(config=prep_cfg, feature_columns=list(tr_ts_df.columns))
                x_tr = prep_ts_tab.fit_transform(tr_ts_df, is_train=True)
                verify_preprocessor_fold_scope(prep_ts_tab.fitted_sample_count, len(tr_idx))
                x_va = prep_ts_tab.transform(va_ts_df, is_train=False)
                x_te = prep_ts_tab.transform(te_ts_df, is_train=False)
                if save_dir is not None:
                    ts_fe.save(save_dir, name=f"fold_{fold_idx}_ts_fe")
                    prep_ts_tab.save(save_dir, name=f"fold_{fold_idx}_prep")
                return x_tr, x_va, x_te

            ts_prep = TimeSeriesPreprocessor(config=prep_cfg)
            x_tr = ts_prep.fit_transform(tr_sig, is_train=True)
            verify_preprocessor_fold_scope(ts_prep.fitted_sample_count, len(tr_idx))
            x_va = ts_prep.transform(va_sig, is_train=False)
            x_te = ts_prep.transform(te_sig, is_train=False)
            if save_dir is not None:
                ts_prep.save(save_dir, name=f"fold_{fold_idx}_prep")
            return x_tr, x_va, x_te

        tr_df = bundle.train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = bundle.train_df.iloc[va_idx].reset_index(drop=True)
        te_df = bundle.test_df.reset_index(drop=True)
        prep_tab = TabularPreprocessor(config=prep_cfg, feature_columns=problem.feature_columns)
        x_tr = prep_tab.fit_transform(tr_df, is_train=True)
        verify_preprocessor_fold_scope(prep_tab.fitted_sample_count, len(tr_idx))
        x_va = prep_tab.transform(va_df, is_train=False)
        x_te = prep_tab.transform(te_df, is_train=False)
        if save_dir is not None:
            prep_tab.save(save_dir, name=f"fold_{fold_idx}_prep")
        if model_family == "cnn_1d":
            return x_tr[:, np.newaxis, :], x_va[:, np.newaxis, :], x_te[:, np.newaxis, :]
        return x_tr, x_va, x_te

    if bundle.train_arrays is None or bundle.test_arrays is None:
        raise DataValidationError(f"Modality {modality} requires image/spectrogram array tensors")
    vis_prep = VisionPreprocessor(config=prep_cfg)
    x_tr = vis_prep.fit_transform(bundle.train_arrays[tr_idx], is_train=True)
    verify_preprocessor_fold_scope(vis_prep.fitted_sample_count, len(tr_idx))
    x_va = vis_prep.transform(bundle.train_arrays[va_idx], is_train=False)
    x_te = vis_prep.transform(bundle.test_arrays, is_train=False)
    if save_dir is not None:
        vis_prep.save(save_dir, name=f"fold_{fold_idx}_prep")
    return x_tr, x_va, x_te


def run_cross_validation(
    experiment_id: str,
    bundle: LoadedDatasetBundle,
    problem: ProblemSpec,
    engine_config: EngineConfig,
    fold_assignments: pd.DataFrame,
    fold_pairs: list[tuple[np.ndarray, np.ndarray]],
    model_family: str,
    model_params: dict[str, Any],
    experiment_dir: Path | None = None,
    resume_from_checkpoints: bool = True,
) -> CVRunResult:
    y_all = _extract_target_array(bundle.train_df, problem)
    train_ids = bundle.train_df[problem.id_column].astype(str).to_numpy()
    test_ids = bundle.test_df[problem.id_column].astype(str).tolist()
    pred_cols = problem.prediction_column_names()
    n_pred_cols = len(pred_cols)

    oof_ids: list[str] = []
    oof_folds: list[int] = []
    oof_preds_list: list[np.ndarray] = []
    test_preds_accum = np.zeros((len(test_ids), n_pred_cols), dtype=np.float64)

    ckpt_mgr = (
        CheckpointManager(experiment_dir / "checkpoints")
        if experiment_dir is not None and engine_config.training.save_checkpoints
        else None
    )
    prep_dir = (
        experiment_dir / "preprocessing"
        if experiment_dir is not None and engine_config.training.save_preprocessing
        else None
    )
    model_dir = (
        experiment_dir / "model"
        if experiment_dir is not None and engine_config.training.save_models
        else None
    )

    all_model_files: list[ModelArtifactFile] = []
    last_fold_manifest: ModelManifest | None = None
    completed_state = (
        ckpt_mgr.load_state().get("completed_folds", []) if (ckpt_mgr and resume_from_checkpoints) else []
    )

    for fold_idx, (tr_idx, va_idx) in enumerate(fold_pairs):
        recovered = (
            ckpt_mgr.load_fold_checkpoint(fold_idx)
            if (ckpt_mgr and resume_from_checkpoints and fold_idx in completed_state)
            else None
        )
        if recovered is not None and model_dir is None:
            rec_va_idx, val_pred_mat, fold_test_mat = recovered
            va_idx = rec_va_idx
        else:
            x_tr, x_va, x_te = prepare_fold_inputs(
                bundle=bundle,
                problem=problem,
                engine_config=engine_config,
                model_family=model_family,
                tr_idx=tr_idx,
                va_idx=va_idx,
                save_dir=prep_dir,
                fold_idx=fold_idx,
            )
            fold_params = dict(model_params)
            fold_params.setdefault("random_state", engine_config.seed + fold_idx)
            if model_family == "catboost" and ckpt_mgr is not None:
                snapshot_file = ckpt_mgr.checkpoint_dir / f"fold_{fold_idx}_catboost.snapshot"
                snapshot_file.parent.mkdir(parents=True, exist_ok=True)
                fold_params.setdefault("snapshot_file", str(snapshot_file))
            adapter = create_model_adapter(
                model_family=model_family,
                task_type=problem.task_type,
                params=fold_params,
                class_ordering=problem.class_ordering,
            )
            adapter.fit(x_tr, y_all[tr_idx], x_va, y_all[va_idx])
            if problem.task_type == TaskType.REGRESSION:
                val_pred_mat = adapter.predict(x_va).reshape(-1, 1)
                fold_test_mat = adapter.predict(x_te).reshape(-1, 1)
            else:
                val_pred_mat = adapter.predict_proba(x_va)
                fold_test_mat = adapter.predict_proba(x_te)

            if model_dir is not None:
                fold_manifest = adapter.save(
                    model_dir=model_dir,
                    experiment_id=experiment_id,
                    artifact_prefix=f"fold_{fold_idx}",
                )
                last_fold_manifest = fold_manifest
                all_model_files.extend(fold_manifest.files)

            if ckpt_mgr is not None:
                ckpt_mgr.save_fold_checkpoint(fold_idx, va_idx, val_pred_mat, fold_test_mat)

        oof_ids.extend(train_ids[va_idx].tolist())
        oof_folds.extend([fold_idx] * len(va_idx))
        oof_preds_list.append(np.asarray(val_pred_mat, dtype=np.float64))
        test_preds_accum += np.asarray(fold_test_mat, dtype=np.float64) / float(len(fold_pairs))

    combined_oof_preds = np.vstack(oof_preds_list)
    raw_oof_df = build_oof_dataframe(
        oof_ids, np.asarray(oof_folds, dtype=np.int64), combined_oof_preds, problem
    )

    expected_valid = fold_assignments[fold_assignments["fold"] >= 0]["sample_id"].astype(str).tolist()
    oof_df = raw_oof_df.set_index("sample_id").loc[expected_valid].reset_index()

    test_pred_df = build_test_prediction_dataframe(test_ids, test_preds_accum, problem)

    validate_oof_predictions(oof_df, fold_assignments, problem)
    validate_test_predictions(test_pred_df, test_ids, problem)
    evaluation = evaluate_cv_predictions(oof_df, bundle.train_df, problem)

    aggregate_manifest: ModelManifest | None = None
    if model_dir is not None and last_fold_manifest is not None:
        aggregate_manifest = ModelManifest(
            experiment_id=experiment_id,
            model_family=last_fold_manifest.model_family,
            model_version=last_fold_manifest.model_version,
            format=last_fold_manifest.format,
            serializer=last_fold_manifest.serializer,
            library_name=last_fold_manifest.library_name,
            library_version=last_fold_manifest.library_version,
            files=all_model_files,
            feature_names=last_fold_manifest.feature_names,
            class_ordering=problem.class_ordering,
            inference_metadata={
                "task_type": problem.task_type.value,
                "modality": problem.modality.value,
                "n_folds": len(fold_pairs),
                "fold_prefixes": [f"fold_{i}" for i in range(len(fold_pairs))],
                "params": model_params,
            },
        )
        atomic_write_json(model_dir / "model_manifest.json", aggregate_manifest.model_dump(mode="json"))

    return CVRunResult(
        oof_df=oof_df,
        test_pred_df=test_pred_df,
        evaluation=evaluation,
        model_manifest=aggregate_manifest,
    )
