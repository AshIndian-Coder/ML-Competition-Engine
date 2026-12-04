from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.core.contracts import canonical_json_hash, utc_now_iso
from ml_engine.tracking.artifact_store import atomic_write_json, atomic_write_parquet


class DatasetCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def build_key(self, dataset_hash: str, transform_spec: dict[str, Any]) -> str:
        return canonical_json_hash({"dataset_hash": dataset_hash, "transform_spec": transform_spec})

    def _entry_dir(self, key: str) -> Path:
        return self.cache_dir / key

    def put_dataframe(
        self,
        dataset_hash: str,
        transform_spec: dict[str, Any],
        frame: pd.DataFrame,
    ) -> str:
        key = self.build_key(dataset_hash, transform_spec)
        entry = self._entry_dir(key)
        entry.mkdir(parents=True, exist_ok=True)
        atomic_write_parquet(entry / "data.parquet", frame)
        atomic_write_json(
            entry / "meta.json",
            {
                "key": key,
                "dataset_hash": dataset_hash,
                "transform_spec": transform_spec,
                "kind": "dataframe",
                "created_at": utc_now_iso(),
            },
        )
        return key

    def get_dataframe(
        self,
        dataset_hash: str,
        transform_spec: dict[str, Any],
    ) -> pd.DataFrame | None:
        key = self.build_key(dataset_hash, transform_spec)
        entry = self._entry_dir(key)
        meta_path = entry / "meta.json"
        data_path = entry / "data.parquet"
        if not meta_path.exists() or not data_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("dataset_hash") != dataset_hash or meta.get("key") != key:
            return None
        return pd.read_parquet(data_path)

    def put_array(
        self,
        dataset_hash: str,
        transform_spec: dict[str, Any],
        array: np.ndarray,
    ) -> str:
        key = self.build_key(dataset_hash, transform_spec)
        entry = self._entry_dir(key)
        entry.mkdir(parents=True, exist_ok=True)
        np.save(entry / "array.npy", array, allow_pickle=False)
        atomic_write_json(
            entry / "meta.json",
            {
                "key": key,
                "dataset_hash": dataset_hash,
                "transform_spec": transform_spec,
                "kind": "array",
                "shape": list(array.shape),
                "created_at": utc_now_iso(),
            },
        )
        return key

    def get_array(
        self,
        dataset_hash: str,
        transform_spec: dict[str, Any],
    ) -> np.ndarray | None:
        key = self.build_key(dataset_hash, transform_spec)
        entry = self._entry_dir(key)
        meta_path = entry / "meta.json"
        arr_path = entry / "array.npy"
        if not meta_path.exists() or not arr_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("dataset_hash") != dataset_hash or meta.get("key") != key:
            return None
        return np.asarray(np.load(arr_path, allow_pickle=False))
