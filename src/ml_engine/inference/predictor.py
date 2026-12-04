from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from ml_engine.core.contracts import BlendConfig, ModelManifest, sha256_file
from ml_engine.core.enums import ChampionSourceType, DataModality, EnsembleStrategy, TaskType
from ml_engine.core.exceptions import ArtifactError, ChecksumMismatchError
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.ensemble.blending import (
    _normalize_probabilities,
    _rank_average_matrices,
    _weighted_sum,
)
from ml_engine.evaluation.oof import build_test_prediction_dataframe, validate_test_predictions
from ml_engine.features.base import BaseFeatureEngineer
from ml_engine.models.base import BaseModelAdapter, align_proba_columns
from ml_engine.preprocessing.base import BasePreprocessor
from ml_engine.problem.spec import ProblemSpec
from ml_engine.tracking.artifact_store import ArtifactStore


class InferencePredictor:
    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store

    def predict_experiment(
        self,
        run_id: str,
        experiment_id: str,
        bundle: LoadedDatasetBundle,
        problem: ProblemSpec,
    ) -> pd.DataFrame:
        exp_dir = self.artifact_store.experiment_dir(run_id, experiment_id)
        model_dir = exp_dir / "model"
        prep_dir = exp_dir / "preprocessing"
        mpath = model_dir / "model_manifest.json"
        if not mpath.exists():
            cached_path = exp_dir / "test_predictions.parquet"
            if cached_path.exists():
                df = pd.read_parquet(cached_path)
                validate_test_predictions(df, bundle.test_df[problem.id_column].astype(str).tolist(), problem)
                return df
            raise ArtifactError(f"No model manifest or predictions for experiment {experiment_id}")

        self.artifact_store.verify_model_artifacts(run_id, experiment_id)
        manifest = ModelManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
        fold_prefixes = manifest.inference_metadata.get("fold_prefixes", ["fold_0"])

        pred_cols = problem.prediction_column_names()
        test_ids = bundle.test_df[problem.id_column].astype(str).tolist()
        accum = np.zeros((len(test_ids), len(pred_cols)), dtype=np.float64)

        for idx, prefix in enumerate(fold_prefixes):
            adapter = BaseModelAdapter.load(model_dir, artifact_prefix=prefix)
            if problem.modality == DataModality.TABULAR:
                fe_manifest = prep_dir / f"fold_{idx}_fe_manifest.json"
                te_in = bundle.test_df
                if fe_manifest.exists():
                    fe = BaseFeatureEngineer.load(prep_dir, name=f"fold_{idx}_fe")
                    te_in = fe.transform(bundle.test_df)
                prep = BasePreprocessor.load(prep_dir, name=f"fold_{idx}_prep")
                x_te = prep.transform(te_in, is_train=False)
            elif problem.modality == DataModality.TIMESERIES and bundle.test_arrays is not None:
                ts_fe_manifest = prep_dir / f"fold_{idx}_ts_fe_manifest.json"
                if ts_fe_manifest.exists():
                    ts_fe = BaseFeatureEngineer.load(prep_dir, name=f"fold_{idx}_ts_fe")
                    ts_df = ts_fe.transform(bundle.test_arrays, bundle.test_df)
                    prep = BasePreprocessor.load(prep_dir, name=f"fold_{idx}_prep")
                    x_te = prep.transform(ts_df, is_train=False)
                else:
                    prep = BasePreprocessor.load(prep_dir, name=f"fold_{idx}_prep")
                    x_te = prep.transform(bundle.test_arrays, is_train=False)
            elif (
                problem.modality in {DataModality.VISION, DataModality.SPECTROGRAM}
                and bundle.test_arrays is not None
            ):
                prep = BasePreprocessor.load(prep_dir, name=f"fold_{idx}_prep")
                x_te = prep.transform(bundle.test_arrays, is_train=False)
            else:
                prep = BasePreprocessor.load(prep_dir, name=f"fold_{idx}_prep")
                x_te = prep.transform(bundle.test_df, is_train=False)
                if manifest.model_family == "cnn_1d":
                    x_te = x_te[:, np.newaxis, :]

            if problem.task_type == TaskType.REGRESSION:
                fold_pred = adapter.predict(x_te).reshape(-1, 1)
            else:
                fold_pred = adapter.predict_proba(x_te)
            accum += np.asarray(fold_pred, dtype=np.float64) / float(len(fold_prefixes))

        result_df = build_test_prediction_dataframe(test_ids, accum, problem)
        validate_test_predictions(result_df, test_ids, problem)
        return result_df

    def predict_ensemble(
        self,
        run_id: str,
        ensemble_id: str,
        bundle: LoadedDatasetBundle,
        problem: ProblemSpec,
    ) -> pd.DataFrame:
        edir = self.artifact_store.ensemble_dir(run_id, ensemble_id)
        blend_cfg = BlendConfig.model_validate(
            json.loads((edir / "blend_config.json").read_text(encoding="utf-8"))
        )
        pred_cols = problem.prediction_column_names()
        test_ids = bundle.test_df[problem.id_column].astype(str).tolist()
        matrices: list[np.ndarray] = []
        for exp_id in blend_cfg.included_models:
            df = self.predict_experiment(run_id, exp_id, bundle, problem)
            aligned = df.set_index(df["sample_id"].astype(str)).loc[test_ids]
            matrices.append(aligned[pred_cols].to_numpy(dtype=np.float64))

        strategy = blend_cfg.averaging_strategy
        if strategy in {EnsembleStrategy.MEAN, EnsembleStrategy.WEIGHTED}:
            combined = _weighted_sum(matrices, blend_cfg.weights, problem.task_type)
        elif strategy == EnsembleStrategy.RANK_AVERAGE:
            combined = _rank_average_matrices(matrices, problem.task_type)
        elif strategy == EnsembleStrategy.STACKING:
            meta_mpath = edir / "meta_model" / "meta_model_manifest.json"
            meta_info = json.loads(meta_mpath.read_text(encoding="utf-8"))
            meta_file = edir / "meta_model" / str(meta_info["filename"])
            if sha256_file(meta_file) != meta_info["sha256"]:
                raise ChecksumMismatchError("Stacking meta_model checksum mismatch")
            loaded_metas = joblib.load(meta_file)
            fold_metas = loaded_metas if isinstance(loaded_metas, list) else [loaded_metas]
            x_stack = np.hstack(matrices)
            combined = np.zeros((x_stack.shape[0], len(pred_cols)), dtype=np.float64)
            for meta_model in fold_metas:
                if problem.task_type == TaskType.REGRESSION:
                    combined[:, 0] += meta_model.predict(x_stack).reshape(-1) / float(len(fold_metas))
                elif problem.task_type == TaskType.MULTILABEL:
                    raw_p = meta_model.predict_proba(x_stack)
                    combined += np.column_stack([np.asarray(p)[:, 1] for p in raw_p]) / float(len(fold_metas))
                else:
                    learned = [int(c) for c in meta_model.classes_]
                    combined += align_proba_columns(
                        meta_model.predict_proba(x_stack), learned, len(problem.class_ordering)
                    ) / float(len(fold_metas))
            combined = _normalize_probabilities(combined, problem.task_type)
        else:
            raise ArtifactError(f"Unsupported ensemble strategy: {strategy}")

        out_df = build_test_prediction_dataframe(test_ids, combined, problem)
        validate_test_predictions(out_df, test_ids, problem)
        return out_df

    def predict_champion(
        self,
        run_id: str,
        bundle: LoadedDatasetBundle,
        problem: ProblemSpec,
    ) -> pd.DataFrame:
        champion = self.artifact_store.load_champion(run_id)
        if champion.source_type == ChampionSourceType.EXPERIMENT:
            return self.predict_experiment(run_id, champion.source_id, bundle, problem)
        return self.predict_ensemble(run_id, champion.source_id, bundle, problem)
