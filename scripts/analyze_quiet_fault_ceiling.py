#!/usr/bin/env python
"""Estimate whether quiet faults still carry learnable signal.

For every fault class we take the quietest-RMS quartile of that class plus all
healthy rows restricted to the same RMS range, then measure how separable they
are with a simple cross-validated logistic regression on the existing v2v3
features.  AUC near 0.5 means the two distributions genuinely overlap (an
information floor no model can beat); AUC well above the current model's
operating error means there is residual signal the ensemble is not using.

This is analysis only: no test data, no submission, no model selection.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from train_factory_doctor import DEFAULT_CONFIG, load_competition_config, load_tables  # noqa: E402


def main() -> None:
    competition = load_competition_config(DEFAULT_CONFIG)
    train_meta, _, _, _ = load_tables(competition)
    features = pd.read_parquet(
        REPO_ROOT / "artifacts/factory_doctor/run_refine/cache/features_train_v2v3.parquet"
    )
    labels = train_meta[competition.target_column].to_numpy()
    class_labels = list(competition.class_labels)
    y = train_meta[competition.target_column].map(
        {label: index for index, label in enumerate(class_labels)}
    ).to_numpy()

    numeric = features.select_dtypes(include=[np.number])
    numeric = numeric.loc[:, numeric.std(axis=0) > 1e-10]
    X = np.nan_to_num(numeric.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    rms = features["rms"].to_numpy()
    print(f"features: {X.shape[1]} numeric columns | rows: {len(y)}")

    healthy = y == class_labels.index("healthy")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for label in class_labels:
        if label == "healthy":
            continue
        class_index = class_labels.index(label)
        fault = y == class_index
        threshold = np.quantile(rms[fault], 0.25)
        # Quiet fault rows + healthy rows in the same low-RMS band.
        band = rms <= np.quantile(rms[fault], 0.50)
        subset = (fault & (rms <= threshold)) | (healthy & band)
        Xs, ys = X[subset], fault[subset].astype(int)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"),
        )
        probs = cross_val_predict(model, Xs, ys, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(ys, probs)
        print(
            f"{label:<15} quietest-quartile rows={int((fault & (rms <= threshold)).sum()):>5} "
            f"| subset={len(ys):>5} | healthy-vs-quiet-fault AUC={auc:.4f}"
        )

    # Reference: the same measurement on the loudest quartile, where errors
    # are near zero, to show what 'separable' looks like on this scale.
    for label in class_labels:
        if label == "healthy":
            continue
        class_index = class_labels.index(label)
        fault = y == class_index
        threshold = np.quantile(rms[fault], 0.75)
        subset = (fault & (rms >= threshold)) | healthy
        Xs, ys = X[subset], fault[subset].astype(int)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"),
        )
        probs = cross_val_predict(model, Xs, ys, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(ys, probs)
        print(f"{label:<15} LOUD reference AUC={auc:.4f}")


if __name__ == "__main__":
    main()
