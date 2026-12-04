from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml_engine.core.contracts import ModelArtifactFile, ModelManifest, sha256_file
from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ChecksumMismatchError, ModelAdapterError
from ml_engine.tracking.artifact_store import atomic_write_json


def encode_targets(
    y: np.ndarray,
    task_type: TaskType,
    class_ordering: list[str],
) -> np.ndarray:
    if task_type == TaskType.REGRESSION:
        return np.asarray(y, dtype=np.float64).reshape(-1)
    if task_type == TaskType.MULTILABEL:
        return np.asarray(y, dtype=np.int64)
    mapping = {cls_name: idx for idx, cls_name in enumerate(class_ordering)}
    try:
        return np.asarray([mapping[str(val)] for val in y], dtype=np.int64)
    except KeyError as exc:
        raise ModelAdapterError(
            f"Target value {exc} not present in canonical class_ordering {class_ordering}"
        ) from exc


def align_proba_columns(
    raw_proba: np.ndarray,
    learned_classes: list[int],
    total_classes: int,
) -> np.ndarray:
    proba = np.asarray(raw_proba, dtype=np.float64)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])
    if proba.shape[1] == total_classes and learned_classes == list(range(total_classes)):
        row_sums = np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
        return proba / row_sums
    aligned = np.full((proba.shape[0], total_classes), 1e-12, dtype=np.float64)
    for src_col, cls_idx in enumerate(learned_classes):
        if 0 <= int(cls_idx) < total_classes:
            aligned[:, int(cls_idx)] = proba[:, src_col]
    aligned /= np.maximum(aligned.sum(axis=1, keepdims=True), 1e-12)
    return aligned


class BaseModelAdapter(ABC):
    model_family: str = "base"
    model_version: str = "1.0.0"
    library_name: str = "scikit-learn"

    def __init__(
        self,
        task_type: TaskType,
        params: dict[str, Any] | None = None,
        class_ordering: list[str] | None = None,
    ) -> None:
        self.task_type = task_type
        self.params: dict[str, Any] = dict(params or {})
        self.class_ordering: list[str] = list(class_ordering or [])
        self.is_fitted: bool = False
        self.feature_names: list[str] = []

    @abstractmethod
    def fit(
        self,
        x_train: Any,
        y_train: np.ndarray,
        x_val: Any | None = None,
        y_val: np.ndarray | None = None,
    ) -> BaseModelAdapter:
        raise NotImplementedError

    @abstractmethod
    def predict(self, x_data: Any) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, x_data: Any) -> np.ndarray:
        if self.task_type == TaskType.REGRESSION:
            raise ModelAdapterError("predict_proba is not applicable for regression tasks")
        raise NotImplementedError

    def library_version(self) -> str:
        import importlib.metadata

        try:
            return importlib.metadata.version(self.library_name)
        except Exception:
            return "unknown"

    def _serialize_payload(self, artifacts_dir: Path, artifact_prefix: str) -> tuple[str, str, list[Path]]:
        target = artifacts_dir / f"{artifact_prefix}.joblib"
        joblib.dump(self, target)
        return "joblib", "joblib", [target]

    def save(
        self,
        model_dir: Path,
        experiment_id: str,
        artifact_prefix: str = "model",
    ) -> ModelManifest:
        if not self.is_fitted:
            raise ModelAdapterError(f"Cannot save unfitted model {self.model_family}")
        artifacts_dir = model_dir / "model_artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        fmt, serializer, saved_files = self._serialize_payload(artifacts_dir, artifact_prefix)
        file_entries = [
            ModelArtifactFile(
                filename=fpath.name,
                sha256=sha256_file(fpath),
                size_bytes=fpath.stat().st_size,
            )
            for fpath in saved_files
        ]
        manifest = ModelManifest(
            experiment_id=experiment_id,
            model_family=self.model_family,
            model_version=self.model_version,
            format=fmt,
            serializer=serializer,
            library_name=self.library_name,
            library_version=self.library_version(),
            files=file_entries,
            feature_names=self.feature_names,
            class_ordering=self.class_ordering,
            inference_metadata={
                "task_type": self.task_type.value,
                "artifact_prefix": artifact_prefix,
            },
        )
        manifest_name = (
            "model_manifest.json" if artifact_prefix == "model" else f"{artifact_prefix}_manifest.json"
        )
        atomic_write_json(model_dir / manifest_name, manifest.model_dump(mode="json"))
        return manifest

    @classmethod
    def load(cls, model_dir: Path, artifact_prefix: str = "model") -> BaseModelAdapter:
        manifest_name = (
            "model_manifest.json" if artifact_prefix == "model" else f"{artifact_prefix}_manifest.json"
        )
        mpath = model_dir / manifest_name
        if not mpath.exists():
            raise ModelAdapterError(f"Model manifest missing: {mpath}")
        manifest = ModelManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
        artifacts_dir = model_dir / "model_artifacts"
        for item in manifest.files:
            fpath = artifacts_dir / item.filename
            if not fpath.exists():
                raise ModelAdapterError(f"Model file missing: {fpath}")
            actual_sha = sha256_file(fpath)
            if actual_sha != item.sha256:
                raise ChecksumMismatchError(
                    f"Untrusted or corrupted model file {fpath}: {actual_sha} != {item.sha256}"
                )
        if manifest.serializer == "torch_state_dict":
            from ml_engine.models.registry import load_torch_adapter_from_artifacts

            return load_torch_adapter_from_artifacts(manifest, artifacts_dir, artifact_prefix)
        primary = artifacts_dir / manifest.files[0].filename
        loaded = joblib.load(primary)
        if not isinstance(loaded, BaseModelAdapter):
            raise ModelAdapterError("Deserialized object is not a valid BaseModelAdapter")
        return loaded
