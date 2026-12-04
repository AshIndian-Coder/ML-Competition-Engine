from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.core.config import EngineConfig
from ml_engine.core.contracts import ModelManifest
from ml_engine.core.enums import DataModality, TaskType
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.evaluation.oof import build_test_prediction_dataframe
from ml_engine.features.factory_doctor import FactoryDoctorFeatureExtractor
from ml_engine.features.tabular import TabularFeatureEngineer
from ml_engine.features.timeseries import TimeSeriesFeatureExtractor
from ml_engine.models.registry import create_model_adapter
from ml_engine.preprocessing.tabular import TabularPreprocessor
from ml_engine.preprocessing.timeseries import TimeSeriesPreprocessor
from ml_engine.preprocessing.vision import VisionPreprocessor
from ml_engine.problem.spec import ProblemSpec


FACTORY_DOCTOR_FEATURE_MODELS = {"feature_based", "catboost", "lightgbm", "xgboost", "random_forest"}


def fit_full_training_model(
    experiment_id: str,
    bundle: LoadedDatasetBundle,
    problem: ProblemSpec,
    engine_config: EngineConfig,
    model_family: str,
    model_params: dict[str, Any],
    output_dir: Path,
) -> tuple[ModelManifest, pd.DataFrame]:
    prep_dir = output_dir / "preprocessing"
    model_dir = output_dir / "model"
    prep_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    y_all = (
        bundle.train_df[problem.target_columns[0]].to_numpy()
        if len(problem.target_columns) == 1
        else bundle.train_df[problem.target_columns].to_numpy()
    )

    if problem.modality == DataModality.TABULAR:
        fe = TabularFeatureEngineer(engine_config.features, problem.feature_columns)
        tr_feat = fe.fit_transform(bundle.train_df)
        te_feat = fe.transform(bundle.test_df)
        prep = TabularPreprocessor(engine_config.preprocessing, list(tr_feat.columns))
        x_tr = prep.fit_transform(tr_feat, is_train=True)
        x_te = prep.transform(te_feat, is_train=False)
        fe.save(prep_dir, name="full_fe")
        prep.save(prep_dir, name="full_prep")
    elif (
        problem.modality == DataModality.TIMESERIES
        and bundle.train_arrays is not None
        and bundle.test_arrays is not None
    ):
        use_factory_doctor_features = (
            engine_config.features.timeseries_feature_profile == "factory_doctor_vibration"
            and model_family in FACTORY_DOCTOR_FEATURE_MODELS
        )
        if model_family == "feature_based" or use_factory_doctor_features:
            if use_factory_doctor_features:
                bearings = bundle.auxiliary_tables.get("bearings")
                ts_fe = FactoryDoctorFeatureExtractor()
                tr_ts = ts_fe.fit_transform(bundle.train_arrays, bundle.train_df, bearings)
                te_ts = ts_fe.transform(bundle.test_arrays, bundle.test_df, bearings)
            else:
                ts_fe = TimeSeriesFeatureExtractor(engine_config.features)
                tr_ts = ts_fe.fit_transform(bundle.train_arrays)
                te_ts = ts_fe.transform(bundle.test_arrays)
            prep_tab = TabularPreprocessor(engine_config.preprocessing, list(tr_ts.columns))
            x_tr = prep_tab.fit_transform(tr_ts, is_train=True)
            x_te = prep_tab.transform(te_ts, is_train=False)
            ts_fe.save(prep_dir, name="full_ts_fe")
            prep_tab.save(prep_dir, name="full_prep")
        else:
            ts_prep = TimeSeriesPreprocessor(engine_config.preprocessing)
            x_tr = ts_prep.fit_transform(bundle.train_arrays, is_train=True)
            x_te = ts_prep.transform(bundle.test_arrays, is_train=False)
            ts_prep.save(prep_dir, name="full_prep")
    elif (
        problem.modality in {DataModality.VISION, DataModality.SPECTROGRAM}
        and bundle.train_arrays is not None
        and bundle.test_arrays is not None
    ):
        vis_prep = VisionPreprocessor(engine_config.preprocessing)
        x_tr = vis_prep.fit_transform(bundle.train_arrays, is_train=True)
        x_te = vis_prep.transform(bundle.test_arrays, is_train=False)
        vis_prep.save(prep_dir, name="full_prep")
    else:
        prep_fallback = TabularPreprocessor(engine_config.preprocessing, problem.feature_columns)
        x_tr = prep_fallback.fit_transform(bundle.train_df, is_train=True)
        x_te = prep_fallback.transform(bundle.test_df, is_train=False)
        prep_fallback.save(prep_dir, name="full_prep")

    params = dict(model_params)
    params.setdefault("random_state", engine_config.seed)
    adapter = create_model_adapter(
        model_family=model_family,
        task_type=problem.task_type,
        params=params,
        class_ordering=problem.class_ordering,
    )
    adapter.fit(x_tr, y_all)
    manifest = adapter.save(model_dir=model_dir, experiment_id=experiment_id, artifact_prefix="full_model")
    preds = (
        adapter.predict(x_te).reshape(-1, 1)
        if problem.task_type == TaskType.REGRESSION
        else adapter.predict_proba(x_te)
    )
    test_ids = bundle.test_df[problem.id_column].astype(str).tolist()
    pred_df = build_test_prediction_dataframe(test_ids, np.asarray(preds, dtype=np.float64), problem)
    return manifest, pred_df
