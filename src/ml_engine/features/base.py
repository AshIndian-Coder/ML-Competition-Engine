from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib

from ml_engine.core.contracts import sha256_file
from ml_engine.core.exceptions import ChecksumMismatchError, PreprocessingError
from ml_engine.tracking.artifact_store import atomic_write_json


class BaseFeatureEngineer(ABC):
    def __init__(self) -> None:
        self.is_fitted: bool = False
        self.generated_columns: list[str] = []

    @abstractmethod
    def fit(self, data: Any) -> BaseFeatureEngineer:
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: Any) -> Any:
        raise NotImplementedError

    def fit_transform(self, data: Any) -> Any:
        self.fit(data)
        return self.transform(data)

    def save(self, directory: Path, name: str = "feature_engineer") -> Path:
        if not self.is_fitted:
            raise PreprocessingError("Cannot save unfitted feature engineer")
        directory.mkdir(parents=True, exist_ok=True)
        fpath = directory / f"{name}.joblib"
        joblib.dump(self, fpath)
        atomic_write_json(
            directory / f"{name}_manifest.json",
            {
                "name": name,
                "filename": fpath.name,
                "sha256": sha256_file(fpath),
                "generated_columns": self.generated_columns,
            },
        )
        return fpath

    @classmethod
    def load(cls, directory: Path, name: str = "feature_engineer") -> BaseFeatureEngineer:
        mpath = directory / f"{name}_manifest.json"
        if not mpath.exists():
            raise PreprocessingError(f"Feature engineer manifest missing: {mpath}")
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        fpath = directory / str(meta["filename"])
        if sha256_file(fpath) != meta["sha256"]:
            raise ChecksumMismatchError(f"Feature engineer checksum mismatch: {fpath}")
        loaded = joblib.load(fpath)
        if not isinstance(loaded, BaseFeatureEngineer):
            raise PreprocessingError("Invalid deserialized feature engineer")
        return loaded
