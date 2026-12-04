from __future__ import annotations

import os
from pathlib import Path

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import (
    DatasetFileEntry,
    DatasetManifest,
    canonical_json_hash,
    generate_id,
    sha256_bytes,
    sha256_file,
)
from ml_engine.data.io import LoadedDatasetBundle, detect_file_format
from ml_engine.data.schema import infer_feature_schema, infer_target_spec, verify_required_columns


def _directory_digest_and_size(directory: Path) -> tuple[str, int, int]:
    entries: list[str] = []
    total_bytes = 0
    file_count = 0
    for file_path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = file_path.relative_to(directory).as_posix()
        entries.append(f"{rel}:{sha256_file(file_path)}")
        total_bytes += file_path.stat().st_size
        file_count += 1
    digest = sha256_bytes("\n".join(entries).encode("utf-8"))
    return digest, total_bytes, file_count


def _safe_relative_label(path: Path, root_dir: Path) -> str:
    try:
        return path.resolve().relative_to(root_dir.resolve()).as_posix()
    except ValueError:
        return os.path.basename(str(path))


def build_dataset_manifest(
    bundle: LoadedDatasetBundle,
    competition: CompetitionConfig,
    root_dir: Path,
) -> DatasetManifest:
    feature_cols = verify_required_columns(bundle.train_df, bundle.test_df, competition)
    feature_schema = infer_feature_schema(bundle.train_df, feature_cols)
    target_spec = infer_target_spec(bundle.train_df, competition)

    file_entries: list[DatasetFileEntry] = []
    for role, path in sorted(bundle.source_files.items()):
        rel_label = _safe_relative_label(path, root_dir)
        fmt = detect_file_format(path)
        if path.is_dir():
            digest, total_bytes, file_count = _directory_digest_and_size(path)
            shape = [file_count]
        else:
            digest = sha256_file(path)
            total_bytes = path.stat().st_size
            if role == "train":
                shape = list(bundle.train_df.shape)
            elif role == "test":
                shape = list(bundle.test_df.shape)
            elif role == "sample_submission" and bundle.sample_submission_df is not None:
                shape = list(bundle.sample_submission_df.shape)
            elif role == "train_signals" and bundle.train_arrays is not None:
                shape = list(bundle.train_arrays.shape)
            elif role == "test_signals" and bundle.test_arrays is not None:
                shape = list(bundle.test_arrays.shape)
            else:
                shape = [total_bytes]
        file_entries.append(
            DatasetFileEntry(
                file_id=f"{competition.competition_id}_{role}",
                role=role,
                relative_path=rel_label,
                source_uri=rel_label,
                file_format=fmt,
                sha256=digest,
                size_bytes=total_bytes,
                shape=shape,
            )
        )

    hash_payload = {
        "competition_id": competition.competition_id,
        "dataset_version": competition.dataset.dataset_version,
        "modality": competition.modality.value,
        "files": [(item.role, item.sha256, item.shape) for item in file_entries],
        "id_column": competition.id_column,
        "target_columns": competition.target_columns,
    }
    dataset_hash = canonical_json_hash(hash_payload)
    return DatasetManifest(
        dataset_id=generate_id("DATA"),
        competition_id=competition.competition_id,
        dataset_version=competition.dataset.dataset_version,
        modality=competition.modality,
        id_column=competition.id_column,
        group_column=competition.group_column,
        time_column=competition.time_column,
        files=file_entries,
        feature_schema=feature_schema,
        target_info=target_spec,
        source_info={
            "kaggle_dataset_slug": competition.dataset.kaggle_dataset_slug,
            "immutable_reference": True,
        },
        dataset_hash=dataset_hash,
    )
