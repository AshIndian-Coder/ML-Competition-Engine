from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.enums import DataModality
from ml_engine.core.exceptions import DataValidationError
from ml_engine.runtime.paths import ProjectPaths

SUPPORTED_TABULAR_SUFFIXES = {".csv", ".tsv", ".parquet", ".pq", ".feather", ".json", ".jsonl"}
SUPPORTED_ARRAY_SUFFIXES = {".npy", ".npz"}
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


@dataclass
class LoadedDatasetBundle:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    sample_submission_df: pd.DataFrame | None = None
    train_arrays: np.ndarray | None = None
    test_arrays: np.ndarray | None = None
    auxiliary_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    source_files: dict[str, Path] = field(default_factory=dict)


def detect_file_format(path: Path) -> str:
    if path.is_dir():
        return "directory"
    suffix = path.suffix.lower()
    if suffix in {".pq", ".parquet"}:
        return "parquet"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"
    if suffix == ".feather":
        return "feather"
    if suffix in {".json", ".jsonl"}:
        return suffix.lstrip(".")
    if suffix in {".npy", ".npz"}:
        return suffix.lstrip(".")
    return suffix.lstrip(".") or "binary"


def load_tabular_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise DataValidationError(f"Dataset file does not exist: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix == ".tsv":
            return pd.read_csv(path, sep="\t")
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        if suffix == ".feather":
            return pd.read_feather(path)
        if suffix == ".json":
            return pd.read_json(path)
        if suffix == ".jsonl":
            return pd.read_json(path, lines=True)
    except Exception as exc:
        raise DataValidationError(f"Failed to load dataset file {path}: {exc}") from exc
    raise DataValidationError(f"Unsupported tabular format for {path}")


def load_array_file(path: Path) -> np.ndarray:
    if not path.exists():
        raise DataValidationError(f"Array file does not exist: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
            return np.asarray(arr)
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                keys = list(archive.keys())
                if not keys:
                    raise DataValidationError(f"Empty NPZ archive: {path}")
                return np.asarray(archive[keys[0]])
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f"Failed to load array file {path}: {exc}") from exc
    raise DataValidationError(f"Unsupported array format for {path}")


def load_images_from_manifest(
    df: pd.DataFrame,
    image_dir: Path,
    image_column: str,
    target_size: tuple[int, int] = (64, 64),
) -> np.ndarray:
    if image_column not in df.columns:
        raise DataValidationError(f"Image column {image_column!r} missing from metadata table")
    if not image_dir.exists():
        raise DataValidationError(f"Image directory does not exist: {image_dir}")
    images: list[np.ndarray] = []
    for rel_name in df[image_column].astype(str).tolist():
        img_path = (image_dir / rel_name).resolve()
        if not img_path.exists():
            raise DataValidationError(f"Referenced image file missing: {img_path}")
        with Image.open(img_path) as img:
            rgb = img.convert("RGB").resize((target_size[1], target_size[0]))
            arr = np.asarray(rgb, dtype=np.float32)
            images.append(np.transpose(arr, (2, 0, 1)))
    return np.stack(images, axis=0)


def load_competition_bundle(
    competition: CompetitionConfig,
    paths: ProjectPaths,
    image_size: tuple[int, int] = (64, 64),
) -> LoadedDatasetBundle:
    ds_cfg = competition.dataset
    train_path = paths.resolve_data_path(ds_cfg.train_path)
    test_path = paths.resolve_data_path(ds_cfg.test_path)
    source_files: dict[str, Path] = {"train": train_path, "test": test_path}

    if train_path.suffix.lower() in SUPPORTED_ARRAY_SUFFIXES:
        _ = load_array_file(train_path)
        _ = load_array_file(test_path)
        raise DataValidationError(
            "Pure array files require a metadata table for sample identifiers and targets"
        )

    train_df = load_tabular_file(train_path)
    test_df = load_tabular_file(test_path)

    sample_sub_df: pd.DataFrame | None = None
    if ds_cfg.sample_submission_path:
        sub_path = paths.resolve_data_path(ds_cfg.sample_submission_path)
        sample_sub_df = load_tabular_file(sub_path)
        source_files["sample_submission"] = sub_path

    train_arrays_opt: np.ndarray | None = None
    test_arrays_opt: np.ndarray | None = None
    auxiliary_tables: dict[str, pd.DataFrame] = {}

    for table_name, relative_path in ds_cfg.auxiliary_paths.items():
        table_path = paths.resolve_data_path(relative_path)
        auxiliary_tables[table_name] = load_tabular_file(table_path)
        source_files[f"auxiliary_{table_name}"] = table_path

    if ds_cfg.signal_path:
        sig_train_path = paths.resolve_data_path(ds_cfg.signal_path)
        train_arrays_opt = load_array_file(sig_train_path)
        source_files["train_signals"] = sig_train_path
        if ds_cfg.test_signal_path:
            sig_test_path = paths.resolve_data_path(ds_cfg.test_signal_path)
            test_arrays_opt = load_array_file(sig_test_path)
            source_files["test_signals"] = sig_test_path

    if competition.modality in {DataModality.VISION, DataModality.SPECTROGRAM} and ds_cfg.image_dir:
        img_dir = paths.resolve_data_path(ds_cfg.image_dir)
        img_col = ds_cfg.image_column or "image_path"
        source_files["image_dir"] = img_dir
        if train_arrays_opt is None and img_col in train_df.columns:
            train_arrays_opt = load_images_from_manifest(train_df, img_dir, img_col, image_size)
        if test_arrays_opt is None and img_col in test_df.columns:
            test_arrays_opt = load_images_from_manifest(test_df, img_dir, img_col, image_size)

    return LoadedDatasetBundle(
        train_df=train_df,
        test_df=test_df,
        sample_submission_df=sample_sub_df,
        train_arrays=train_arrays_opt,
        test_arrays=test_arrays_opt,
        auxiliary_tables=auxiliary_tables,
        source_files=source_files,
    )
