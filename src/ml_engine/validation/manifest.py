from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.core.config import ValidationConfig
from ml_engine.core.contracts import SplitManifest, canonical_json_hash, generate_id
from ml_engine.core.enums import TaskType
from ml_engine.core.exceptions import SplitCompatibilityError
from ml_engine.validation.leakage_checks import verify_no_split_leakage
from ml_engine.validation.strategies import GeneratedSplits, generate_splits


def compute_split_hash(
    dataset_hash: str,
    validation_config: ValidationConfig,
    fold_assignments: pd.DataFrame,
    custom_payload: dict[str, Any] | None = None,
) -> str:
    pairs = list(
        zip(
            fold_assignments["sample_id"].astype(str).tolist(),
            fold_assignments["fold"].astype(int).tolist(),
            strict=True,
        )
    )
    payload = {
        "dataset_hash": dataset_hash,
        "strategy": validation_config.strategy.value,
        "n_splits": validation_config.n_splits,
        "seed": validation_config.seed,
        "assignments": pairs,
        "custom": custom_payload or {},
    }
    return canonical_json_hash(payload)


def create_and_validate_splits(
    run_id: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_column: str,
    target_columns: list[str],
    task_type: TaskType,
    dataset_hash: str,
    validation_config: ValidationConfig,
) -> tuple[SplitManifest, GeneratedSplits]:
    generated = generate_splits(
        train_df=train_df,
        id_column=id_column,
        target_columns=target_columns,
        task_type=task_type,
        validation_config=validation_config,
    )
    verify_no_split_leakage(
        train_df=train_df,
        test_df=test_df,
        id_column=id_column,
        fold_pairs=generated.fold_pairs,
        group_column=validation_config.group_column,
        time_column=validation_config.time_column if generated.is_temporal else None,
    )
    split_hash = compute_split_hash(
        dataset_hash=dataset_hash,
        validation_config=validation_config,
        fold_assignments=generated.fold_assignments,
        custom_payload=generated.custom_payload,
    )
    fold_sizes = {str(idx): int(len(va_idx)) for idx, (_, va_idx) in enumerate(generated.fold_pairs)}
    manifest = SplitManifest(
        split_id=generate_id("SPLIT"),
        run_id=run_id,
        strategy=validation_config.strategy,
        n_splits=validation_config.n_splits,
        seed=validation_config.seed,
        shuffle=validation_config.shuffle,
        group_column=validation_config.group_column,
        time_column=validation_config.time_column,
        purge_gap=validation_config.purge_gap,
        dataset_hash=dataset_hash,
        split_hash=split_hash,
        sample_count=len(train_df),
        fold_sizes=fold_sizes,
        details={"is_temporal": generated.is_temporal},
    )
    return manifest, generated


def resolve_fold_indices(
    train_df: pd.DataFrame,
    id_column: str,
    split_manifest: SplitManifest,
    fold_assignments: pd.DataFrame,
    run_dir: Path | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    train_ids = train_df[id_column].astype(str).tolist()
    id_to_pos = {sid: idx for idx, sid in enumerate(train_ids)}
    assigned_ids = fold_assignments["sample_id"].astype(str).tolist()
    if set(train_ids) != set(assigned_ids):
        raise SplitCompatibilityError("Fold assignment sample IDs do not match training dataset IDs")

    if split_manifest.custom_split_ref and run_dir is not None:
        custom_file = run_dir / split_manifest.custom_split_ref
        if not custom_file.exists():
            raise SplitCompatibilityError(f"Missing custom split file: {custom_file}")
        custom_data = json.loads(custom_file.read_text(encoding="utf-8"))
        folds_map = custom_data.get("folds", {})
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for fold_idx in range(split_manifest.n_splits):
            entry = folds_map[str(fold_idx)]
            tr_idx = np.asarray([id_to_pos[sid] for sid in entry["train_ids"]], dtype=np.int64)
            va_idx = np.asarray([id_to_pos[sid] for sid in entry["val_ids"]], dtype=np.int64)
            pairs.append((tr_idx, va_idx))
        return pairs

    reindexed = fold_assignments.set_index(fold_assignments["sample_id"].astype(str)).loc[train_ids]
    fold_values = reindexed["fold"].to_numpy(dtype=np.int64)
    pairs = []
    for fold_idx in range(split_manifest.n_splits):
        va_idx = np.where(fold_values == fold_idx)[0]
        tr_idx = np.where((fold_values >= 0) & (fold_values != fold_idx))[0]
        if len(va_idx) == 0 or len(tr_idx) == 0:
            raise SplitCompatibilityError(f"Empty train or validation split on fold {fold_idx}")
        pairs.append((tr_idx, va_idx))
    return pairs
