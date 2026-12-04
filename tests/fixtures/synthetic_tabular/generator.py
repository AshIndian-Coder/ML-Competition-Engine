from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def create_binary_tabular_fixture(base_dir: Path, n_train: int = 120, n_test: int = 40) -> Path:
    rng = np.random.default_rng(101)
    data_dir = base_dir / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    x1 = rng.normal(0.0, 1.0, size=n_train + n_test)
    x2 = rng.normal(1.5, 2.0, size=n_train + n_test)
    x3 = rng.uniform(-2.0, 2.0, size=n_train + n_test)
    cats = rng.choice(["alpha", "beta", "gamma"], size=n_train + n_test)
    x2[rng.random(n_train + n_test) < 0.08] = np.nan

    logits = 1.4 * x1 - 0.8 * np.nan_to_num(x2, nan=1.5) + 0.6 * x3 + (cats == "alpha") * 0.9
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_all = (rng.random(n_train + n_test) < probs).astype(int)

    train_df = pd.DataFrame(
        {
            "id": [f"TR_{i:04d}" for i in range(n_train)],
            "num_1": x1[:n_train],
            "num_2": x2[:n_train],
            "num_3": x3[:n_train],
            "cat_1": cats[:n_train],
            "target": y_all[:n_train],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [f"TE_{i:04d}" for i in range(n_test)],
            "num_1": x1[n_train:],
            "num_2": x2[n_train:],
            "num_3": x3[n_train:],
            "cat_1": cats[n_train:],
        }
    )
    sub_df = pd.DataFrame({"id": test_df["id"], "target": np.zeros(n_test, dtype=float)})

    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)

    cfg = {
        "seed": 42,
        "validation": {"strategy": "stratified_kfold", "n_splits": 4, "shuffle": True, "seed": 42},
        "competition": {
            "competition_id": "synth_binary_tabular",
            "task_type": "binary",
            "modality": "tabular",
            "id_column": "id",
            "target_columns": ["target"],
            "metric": "roc_auc",
            "dataset": {
                "train_path": "data/raw/train.csv",
                "test_path": "data/raw/test.csv",
                "sample_submission_path": "data/raw/sample_submission.csv",
                "kaggle_dataset_slug": "synth_binary_tabular",
            },
            "submission": {
                "id_column": "id",
                "target_columns": ["target"],
                "probabilities": True,
            },
            "candidate_models": ["linear", "random_forest", "lightgbm"],
        },
    }
    cfg_path = base_dir / "competition.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def create_multiclass_tabular_fixture(base_dir: Path, n_train: int = 150, n_test: int = 35) -> Path:
    rng = np.random.default_rng(202)
    data_dir = base_dir / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    f1 = rng.normal(size=n_train + n_test)
    f2 = rng.normal(size=n_train + n_test)
    cat = rng.choice(["red", "green", "blue", "yellow"], size=n_train + n_test)
    raw_cls = rng.choice(["class_a", "class_b", "class_c"], size=n_train, p=[0.65, 0.23, 0.12])

    train_df = pd.DataFrame(
        {
            "row_id": [f"MTR_{i:04d}" for i in range(n_train)],
            "f1": f1[:n_train],
            "f2": f2[:n_train],
            "color": cat[:n_train],
            "label": raw_cls,
        }
    )
    test_df = pd.DataFrame(
        {
            "row_id": [f"MTE_{i:04d}" for i in range(n_test)],
            "f1": f1[n_train:],
            "f2": f2[n_train:],
            "color": cat[n_train:],
        }
    )
    sub_df = pd.DataFrame(
        {
            "row_id": test_df["row_id"],
            "class_a": 1.0 / 3.0,
            "class_b": 1.0 / 3.0,
            "class_c": 1.0 / 3.0,
        }
    )
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)

    cfg = {
        "seed": 42,
        "validation": {"strategy": "stratified_kfold", "n_splits": 3, "shuffle": True, "seed": 42},
        "competition": {
            "competition_id": "synth_multiclass_imbalanced",
            "task_type": "multiclass",
            "modality": "tabular",
            "id_column": "row_id",
            "target_columns": ["label"],
            "class_labels": ["class_a", "class_b", "class_c"],
            "metric": "log_loss",
            "dataset": {
                "train_path": "data/raw/train.csv",
                "test_path": "data/raw/test.csv",
                "sample_submission_path": "data/raw/sample_submission.csv",
            },
            "submission": {
                "id_column": "row_id",
                "target_columns": ["class_a", "class_b", "class_c"],
                "probabilities": True,
            },
            "candidate_models": ["linear", "random_forest"],
        },
    }
    cfg_path = base_dir / "multiclass.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def create_regression_tabular_fixture(base_dir: Path, n_train: int = 100, n_test: int = 30) -> Path:
    rng = np.random.default_rng(303)
    data_dir = base_dir / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    x1 = rng.normal(0.0, 2.0, size=n_train + n_test)
    x2 = rng.uniform(0.0, 10.0, size=n_train + n_test)
    seg = rng.choice(["s1", "s2"], size=n_train + n_test)
    y = 3.5 * x1[:n_train] + 1.2 * x2[:n_train] + rng.normal(0.0, 0.4, size=n_train)

    train_df = pd.DataFrame(
        {
            "sample_id": [f"RTR_{i:04d}" for i in range(n_train)],
            "x1": x1[:n_train],
            "x2": x2[:n_train],
            "segment": seg[:n_train],
            "price": y,
        }
    )
    test_df = pd.DataFrame(
        {
            "sample_id": [f"RTE_{i:04d}" for i in range(n_test)],
            "x1": x1[n_train:],
            "x2": x2[n_train:],
            "segment": seg[n_train:],
        }
    )
    sub_df = pd.DataFrame({"sample_id": test_df["sample_id"], "price": 0.0})
    train_df.to_parquet(data_dir / "train.parquet", index=False)
    test_df.to_parquet(data_dir / "test.parquet", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)

    cfg = {
        "seed": 42,
        "validation": {"strategy": "kfold", "n_splits": 4, "shuffle": True, "seed": 42},
        "competition": {
            "competition_id": "synth_regression",
            "task_type": "regression",
            "modality": "tabular",
            "id_column": "sample_id",
            "target_columns": ["price"],
            "metric": "rmse",
            "dataset": {
                "train_path": "data/raw/train.parquet",
                "test_path": "data/raw/test.parquet",
                "sample_submission_path": "data/raw/sample_submission.csv",
            },
            "submission": {
                "id_column": "sample_id",
                "target_columns": ["price"],
                "probabilities": False,
            },
            "candidate_models": ["linear", "random_forest"],
        },
    }
    cfg_path = base_dir / "regression.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def create_grouped_tabular_fixture(base_dir: Path, n_train: int = 120, n_test: int = 30) -> Path:
    rng = np.random.default_rng(404)
    data_dir = base_dir / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    groups = [f"GRP_{i % 12:02d}" for i in range(n_train)]
    x1 = rng.normal(size=n_train + n_test)
    x2 = rng.normal(size=n_train + n_test)
    y = ((x1[:n_train] + x2[:n_train]) > 0.0).astype(int)

    train_df = pd.DataFrame(
        {
            "id": [f"GTR_{i:04d}" for i in range(n_train)],
            "patient_id": groups,
            "x1": x1[:n_train],
            "x2": x2[:n_train],
            "outcome": y,
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [f"GTE_{i:04d}" for i in range(n_test)],
            "patient_id": [f"GRP_TEST_{i % 5:02d}" for i in range(n_test)],
            "x1": x1[n_train:],
            "x2": x2[n_train:],
        }
    )
    sub_df = pd.DataFrame({"id": test_df["id"], "outcome": 0.5})
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)

    cfg = {
        "seed": 42,
        "validation": {
            "strategy": "stratified_group_kfold",
            "n_splits": 4,
            "shuffle": True,
            "seed": 42,
            "group_column": "patient_id",
        },
        "competition": {
            "competition_id": "synth_grouped",
            "task_type": "binary",
            "modality": "tabular",
            "id_column": "id",
            "target_columns": ["outcome"],
            "group_column": "patient_id",
            "metric": "roc_auc",
            "dataset": {
                "train_path": "data/raw/train.csv",
                "test_path": "data/raw/test.csv",
                "sample_submission_path": "data/raw/sample_submission.csv",
            },
            "submission": {
                "id_column": "id",
                "target_columns": ["outcome"],
                "probabilities": True,
            },
            "candidate_models": ["linear", "random_forest"],
        },
    }
    cfg_path = base_dir / "grouped.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def create_multilabel_tabular_fixture(base_dir: Path, n_train: int = 100, n_test: int = 25) -> Path:
    rng = np.random.default_rng(505)
    data_dir = base_dir / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    x1 = rng.normal(size=n_train + n_test)
    x2 = rng.normal(size=n_train + n_test)
    t1 = (x1[:n_train] > 0.0).astype(int)
    t2 = (x2[:n_train] > 0.0).astype(int)

    train_df = pd.DataFrame(
        {
            "id": [f"MLTR_{i:04d}" for i in range(n_train)],
            "x1": x1[:n_train],
            "x2": x2[:n_train],
            "tag_a": t1,
            "tag_b": t2,
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [f"MLTE_{i:04d}" for i in range(n_test)],
            "x1": x1[n_train:],
            "x2": x2[n_train:],
        }
    )
    sub_df = pd.DataFrame({"id": test_df["id"], "tag_a": 0.5, "tag_b": 0.5})
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)

    cfg = {
        "seed": 42,
        "validation": {"strategy": "kfold", "n_splits": 3, "shuffle": True, "seed": 42},
        "competition": {
            "competition_id": "synth_multilabel",
            "task_type": "multilabel",
            "modality": "tabular",
            "id_column": "id",
            "target_columns": ["tag_a", "tag_b"],
            "metric": "log_loss",
            "dataset": {
                "train_path": "data/raw/train.csv",
                "test_path": "data/raw/test.csv",
                "sample_submission_path": "data/raw/sample_submission.csv",
            },
            "submission": {
                "id_column": "id",
                "target_columns": ["tag_a", "tag_b"],
                "probabilities": True,
            },
            "candidate_models": ["linear", "random_forest"],
        },
    }
    cfg_path = base_dir / "multilabel.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path
