from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib

from ml_engine.core.config import PreprocessingConfig
from ml_engine.core.contracts import sha256_file
from ml_engine.core.enums import DataModality
from ml_engine.core.exceptions import ChecksumMismatchError, PreprocessingError
from ml_engine.tracking.artifact_store import atomic_write_json


class BasePreprocessor(ABC):
    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        self.is_fitted: bool = False
        self.fitted_sample_count: int = 0
        self.feature_names_out: list[str] = []

    @abstractmethod
    def fit(self, data: Any) -> BasePreprocessor:
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: Any, is_train: bool = False) -> Any:
        raise NotImplementedError

    def fit_transform(self, data: Any, is_train: bool = True) -> Any:
        self.fit(data)
        return self.transform(data, is_train=is_train)

    def save(self, directory: Path, name: str = "preprocessor") -> Path:
        if not self.is_fitted:
            raise PreprocessingError("Cannot save an unfitted preprocessor")
        directory.mkdir(parents=True, exist_ok=True)
        artifact_file = directory / f"{name}.joblib"
        joblib.dump(self, artifact_file)
        manifest_file = directory / f"{name}_manifest.json"
        atomic_write_json(
            manifest_file,
            {
                "name": name,
                "class_name": self.__class__.__name__,
                "filename": artifact_file.name,
                "sha256": sha256_file(artifact_file),
                "fitted_sample_count": self.fitted_sample_count,
                "feature_names_out": self.feature_names_out,
            },
        )
        return artifact_file

    @classmethod
    def load(cls, directory: Path, name: str = "preprocessor") -> BasePreprocessor:
        manifest_file = directory / f"{name}_manifest.json"
        if not manifest_file.exists():
            raise PreprocessingError(f"Preprocessor manifest not found: {manifest_file}")
        meta = json.loads(manifest_file.read_text(encoding="utf-8"))
        artifact_file = directory / str(meta["filename"])
        if not artifact_file.exists():
            raise PreprocessingError(f"Preprocessor artifact missing: {artifact_file}")
        actual_sha = sha256_file(artifact_file)
        if actual_sha != meta["sha256"]:
            raise ChecksumMismatchError(
                f"Preprocessor checksum mismatch for {artifact_file}: {actual_sha} != {meta['sha256']}"
            )
        loaded = joblib.load(artifact_file)
        if not isinstance(loaded, BasePreprocessor):
            raise PreprocessingError("Invalid deserialized preprocessor object")
        return loaded


def build_preprocessor(
    modality: DataModality,
    config: PreprocessingConfig,
    feature_columns: list[str] | None = None,
) -> BasePreprocessor:
    from ml_engine.preprocessing.tabular import TabularPreprocessor
    from ml_engine.preprocessing.timeseries import TimeSeriesPreprocessor
    from ml_engine.preprocessing.vision import VisionPreprocessor

    if modality == DataModality.TABULAR:
        return TabularPreprocessor(config=config, feature_columns=feature_columns)
    if modality == DataModality.TIMESERIES:
        return TimeSeriesPreprocessor(config=config)
    if modality in {DataModality.VISION, DataModality.SPECTROGRAM}:
        return VisionPreprocessor(config=config)
    raise PreprocessingError(f"Unsupported modality for preprocessing: {modality}")
