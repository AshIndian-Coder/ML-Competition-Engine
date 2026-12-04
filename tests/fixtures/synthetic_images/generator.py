from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image


def create_vision_fixture(
    base_dir: Path,
    n_train: int = 24,
    n_test: int = 8,
    img_size: int = 32,
) -> Path:
    rng = np.random.default_rng(707)
    data_dir = base_dir / "data" / "raw"
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    for i in range(n_train):
        cls = i % 2
        base_val = 190 if cls == 1 else 60
        pixels = np.clip(rng.normal(base_val, 25, size=(img_size, img_size, 3)), 0, 255).astype(np.uint8)
        fname = f"train_{i:03d}.png"
        Image.fromarray(pixels, mode="RGB").save(img_dir / fname)
        train_rows.append({"img_id": f"IMG_TR_{i:03d}", "image_file": fname, "target": cls})

    test_rows = []
    for i in range(n_test):
        pixels = rng.integers(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)
        fname = f"test_{i:03d}.png"
        Image.fromarray(pixels, mode="RGB").save(img_dir / fname)
        test_rows.append({"img_id": f"IMG_TE_{i:03d}", "image_file": fname})

    train_df = pd.DataFrame(train_rows)
    test_df = pd.DataFrame(test_rows)
    sub_df = pd.DataFrame({"img_id": test_df["img_id"], "target": 0.5})
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    sub_df.to_csv(data_dir / "sample_submission.csv", index=False)

    cfg = {
        "seed": 42,
        "preprocessing": {"image_size": [img_size, img_size], "augment_train": True},
        "validation": {"strategy": "stratified_kfold", "n_splits": 3, "shuffle": True, "seed": 42},
        "competition": {
            "competition_id": "synth_vision_binary",
            "task_type": "binary",
            "modality": "vision",
            "id_column": "img_id",
            "target_columns": ["target"],
            "metric": "roc_auc",
            "dataset": {
                "train_path": "data/raw/train.csv",
                "test_path": "data/raw/test.csv",
                "sample_submission_path": "data/raw/sample_submission.csv",
                "image_dir": "data/raw/images",
                "image_column": "image_file",
            },
            "submission": {
                "id_column": "img_id",
                "target_columns": ["target"],
                "probabilities": True,
            },
            "candidate_models": ["cnn"],
        },
    }
    cfg_path = base_dir / "vision.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path
