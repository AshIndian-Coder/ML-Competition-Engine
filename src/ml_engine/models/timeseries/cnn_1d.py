from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ml_engine.core.contracts import ModelArtifactFile, ModelManifest, sha256_file
from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import ModelAdapterError, OptionalDependencyError
from ml_engine.models.base import BaseModelAdapter, encode_targets
from ml_engine.preprocessing.timeseries import _ensure_3d_signal
from ml_engine.tracking.artifact_store import atomic_write_json


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise OptionalDependencyError("torch is required for neural network adapters") from exc


class CNN1DAdapter(BaseModelAdapter):
    model_family = "cnn_1d"
    model_version = "1.0.0"
    library_name = "torch"

    def __init__(
        self,
        task_type: TaskType,
        params: dict[str, Any] | None = None,
        class_ordering: list[str] | None = None,
    ) -> None:
        super().__init__(task_type=task_type, params=params, class_ordering=class_ordering)
        self._network: Any = None
        self.in_channels: int = 1
        self.out_dim: int = 1

    def _build_network(self, in_channels: int, out_dim: int) -> Any:
        torch = _require_torch()
        nn = torch.nn
        c1 = int(self.params.get("base_channels", 16))
        dropout = float(self.params.get("dropout", 0.1))
        return nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(c1, c1 * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c1 * 2, out_dim),
        )

    def _resolve_out_dim(self, y_enc: np.ndarray) -> int:
        if self.task_type == TaskType.REGRESSION:
            return 1
        if self.task_type == TaskType.MULTILABEL:
            return int(y_enc.shape[1])
        return len(self.class_ordering)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> CNN1DAdapter:
        torch = _require_torch()
        signals = _ensure_3d_signal(x_train)
        y_enc = encode_targets(y_train, self.task_type, self.class_ordering)
        self.in_channels = int(signals.shape[1])
        self.out_dim = self._resolve_out_dim(y_enc)
        seed = int(self.params.get("random_state", 42))
        torch.manual_seed(seed)

        requested_device = str(self.params.get("device", "auto"))
        device = "cuda" if requested_device in {"auto", "cuda"} and torch.cuda.is_available() else "cpu"
        batch_size = max(4, int(self.params.get("batch_size", 32)))
        epochs = max(1, int(self.params.get("epochs", 8)))
        lr = float(self.params.get("learning_rate", 1e-3))

        net = self._build_network(self.in_channels, self.out_dim).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        if self.task_type == TaskType.REGRESSION:
            criterion = torch.nn.MSELoss()
        elif self.task_type == TaskType.MULTILABEL:
            criterion = torch.nn.BCEWithLogitsLoss()
        else:
            criterion = torch.nn.CrossEntropyLoss()

        x_tensor = torch.tensor(signals, dtype=torch.float32)
        if self.task_type == TaskType.REGRESSION:
            y_tensor = torch.tensor(y_enc.reshape(-1, 1), dtype=torch.float32)
        elif self.task_type == TaskType.MULTILABEL:
            y_tensor = torch.tensor(y_enc, dtype=torch.float32)
        else:
            y_tensor = torch.tensor(y_enc, dtype=torch.long)

        net.train()
        n = len(x_tensor)
        for _ in range(epochs):
            for start in range(0, n, batch_size):
                bx = x_tensor[start : start + batch_size].to(device)
                by = y_tensor[start : start + batch_size].to(device)
                optimizer.zero_grad()
                logits = net(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

        self._network = net.to("cpu").eval()
        self.is_fitted = True
        return self

    def _forward_logits(self, x_data: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._network is None:
            raise ModelAdapterError("CNN1DAdapter is not fitted")
        torch = _require_torch()
        signals = _ensure_3d_signal(x_data)
        self._network.eval()
        outputs: list[np.ndarray] = []
        batch_size = max(8, int(self.params.get("batch_size", 64)))
        with torch.no_grad():
            for start in range(0, len(signals), batch_size):
                bx = torch.tensor(signals[start : start + batch_size], dtype=torch.float32)
                outputs.append(self._network(bx).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def predict(self, x_data: np.ndarray) -> np.ndarray:
        logits = self._forward_logits(x_data)
        if self.task_type == TaskType.REGRESSION:
            return logits.reshape(-1).astype(np.float64)
        if self.task_type == TaskType.MULTILABEL:
            return (self.predict_proba(x_data) >= 0.5).astype(np.int64)
        probs = self.predict_proba(x_data)
        indices = np.argmax(probs, axis=1)
        return np.asarray([self.class_ordering[int(i)] for i in indices])

    def predict_proba(self, x_data: np.ndarray) -> np.ndarray:
        if self.task_type == TaskType.REGRESSION:
            raise ModelAdapterError("predict_proba unavailable for regression")
        torch = _require_torch()
        logits = torch.tensor(self._forward_logits(x_data), dtype=torch.float64)
        if self.task_type == TaskType.MULTILABEL:
            return torch.sigmoid(logits).numpy()
        return torch.softmax(logits, dim=1).numpy()

    def save(
        self,
        model_dir: Path,
        experiment_id: str,
        artifact_prefix: str = "model",
    ) -> ModelManifest:
        if not self.is_fitted or self._network is None:
            raise ModelAdapterError("Cannot save unfitted CNN1DAdapter")
        torch = _require_torch()
        artifacts_dir = model_dir / "model_artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        weights_file = artifacts_dir / f"{artifact_prefix}.pt"
        torch.save(self._network.state_dict(), weights_file)
        entry = ModelArtifactFile(
            filename=weights_file.name,
            sha256=sha256_file(weights_file),
            size_bytes=weights_file.stat().st_size,
        )
        manifest = ModelManifest(
            experiment_id=experiment_id,
            model_family=self.model_family,
            model_version=self.model_version,
            format="pt",
            serializer="torch_state_dict",
            library_name=self.library_name,
            library_version=self.library_version(),
            files=[entry],
            feature_names=self.feature_names,
            class_ordering=self.class_ordering,
            inference_metadata={
                "task_type": self.task_type.value,
                "artifact_prefix": artifact_prefix,
                "in_channels": self.in_channels,
                "out_dim": self.out_dim,
                "params": self.params,
            },
        )
        manifest_name = (
            "model_manifest.json" if artifact_prefix == "model" else f"{artifact_prefix}_manifest.json"
        )
        atomic_write_json(model_dir / manifest_name, manifest.model_dump(mode="json"))
        return manifest

    def load_torch_artifacts(
        self,
        artifacts_dir: Path,
        artifact_prefix: str,
        metadata: dict[str, Any],
    ) -> None:
        torch = _require_torch()
        self.in_channels = int(metadata["in_channels"])
        self.out_dim = int(metadata["out_dim"])
        self.params = dict(metadata.get("params", {}))
        net = self._build_network(self.in_channels, self.out_dim)
        state = torch.load(
            artifacts_dir / f"{artifact_prefix}.pt",
            map_location="cpu",
            weights_only=True,
        )
        net.load_state_dict(state)
        self._network = net.eval()
        self.is_fitted = True
