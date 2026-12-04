from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def create_signal_timeseries_fixture(
    base_dir: Path,
    n_train: int = 80,
    n_test: int = 20,
    seq_len: int = 64,
    temporal_split: bool = False,
) -> Path:
    rng = np.random.default_rng(606)
    data_dir = base_dir / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    t_axis = np.linspace(0.0, 2.0 * np.pi, seq_len, dtype=np.float32)
    train_signals = np.zeros((n_train, 2, seq_len), dtype=np.float32)
    targets = np.zeros(n_train, dtype=int)
    for i in range(n_train):
        cls = i % 2
        freq = 3.0 if cls == 1 else 1.0
        train_signals[i, 0] = np.sin(freq * t_axis) + rng.normal(0.0, 0.15, size=seq_len)
        train_signals[i, 1] = np.cos(freq * t_axis) + rng.normal(0.0, 0.15, size=seq_len)
        targets[i] = cls

    test_signals = rng.normal(0.0, 1.0, size=(n_test, 2, seq_len)).astype(np.float32)
    np.save(data_dir / "train_signals.npy", train_signals)
    np.save(data_dir / "test_signals.npy", test_signals)

    train_df = pd.DataFrame(
        {
            "sig_id": [f"STR_{i:04d}" for i in range(n_train)],
            "timestamp": np.arange(n_train, dtype=int),
            "sensor_gain": rng.uniform(0.8, 1.2, size=n_train),
            "target": targets,
        }
    )
    test_df = pd.DataFrame(
        {
            "sig_id": [f"STE_{i:04d}" for i in range(n_test)],
            "timestamp": np.arange(n_train, n_train + n_test, dtype=int),
            "sensor_gain": rng.uniform(0.8, 1.2, size=n_test),
        }
    )
    sub_df = pd.DataFrame({"sig_id": test_df["sig_id"], "target": 0.5})
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)

    val_cfg = (
        {
            "strategy": "purged_temporal",
            "n_splits": 3,
            "shuffle": False,
            "seed": 42,
            "time_column": "timestamp",
            "purge_gap": 2,
        }
        if temporal_split
        else {"strategy": "stratified_kfold", "n_splits": 4, "shuffle": True, "seed": 42}
    )
    cfg = {
        "seed": 42,
        "validation": val_cfg,
        "competition": {
            "competition_id": "synth_timeseries_signals",
            "task_type": "binary",
            "modality": "timeseries",
            "id_column": "sig_id",
            "target_columns": ["target"],
            "time_column": "timestamp" if temporal_split else None,
            "metric": "roc_auc",
            "dataset": {
                "train_path": "data/raw/train.csv",
                "test_path": "data/raw/test.csv",
                "sample_submission_path": "data/raw/sample_submission.csv",
                "signal_path": "data/raw/train_signals.npy",
                "test_signal_path": "data/raw/test_signals.npy",
            },
            "submission": {
                "id_column": "sig_id",
                "target_columns": ["target"],
                "probabilities": True,
            },
            "candidate_models": ["feature_based", "cnn_1d"],
        },
    }
    cfg_path = base_dir / "timeseries.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path
