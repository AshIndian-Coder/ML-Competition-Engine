#!/usr/bin/env python
"""Why does the ensemble still confuse quiet imbalance with healthy?

Fits the healthy residualizer (analysis-only, all train healthy rows), then
checks whether raw or machine-conditional residual 1X measurements separate
the exact rows the current stack gets wrong.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    sys.path.insert(0, str(extra))

from ml_engine.features.factory_doctor_residual import HealthyResidualizer  # noqa: E402

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]

meta = pd.read_csv(REPO_ROOT / "data/factory_doctor_round1/train_machines.csv")
features = pd.read_parquet(REPO_ROOT / "artifacts/factory_doctor/run_refine/cache/features_train_v2v3.parquet")
y = meta["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
probs = np.load(REPO_ROOT / "artifacts/factory_doctor/stack_refine/oof_probs.npy")
pred = probs.argmax(axis=1)
conf = probs.max(axis=1)
errors = (pred != y) & (conf < 0.98)  # hard errors, excluding likely label noise

residualizer = HealthyResidualizer().fit(features, meta, y == 1)
residuals = residualizer.transform(features, meta)
rms = features["rms"].to_numpy()

healthy = y == 1
imbalance = y == 2
quiet_band = rms <= np.quantile(rms[imbalance], 0.50)
subset = (imbalance & quiet_band) | (healthy & quiet_band)
target = imbalance[subset].astype(int)

candidates = [
    "v3_order_1_log_amp",
    "v3_order_1_rel_rms",
    "v3_order_1_snr",
    "v3_share_1x",
    "order_1_amp" if "order_1_amp" in features.columns else "v3_rms",
]
print("=== quiet-band imbalance-vs-healthy single-feature AUC ===")
for column in candidates:
    if column not in features.columns:
        continue
    raw_auc = roc_auc_score(target, features.loc[subset, column])
    res_col = f"res_{column}"
    res_auc = roc_auc_score(target, residuals.loc[subset, res_col])
    print(f"{column:<28} raw={raw_auc:.4f} | machine-conditional residual={res_auc:.4f}")

missed = errors & imbalance & (pred == 1)
print(f"\n=== the {int(missed.sum())} imbalance rows the stack calls healthy ===")
for column in ["v3_order_1_log_amp", "v3_order_1_rel_rms", "v3_order_1_snr", "v3_share_1x"]:
    res_col = f"res_{column}"
    healthy_ref = residuals.loc[healthy & quiet_band, res_col]
    p95 = healthy_ref.quantile(0.95)
    missed_z = residuals.loc[missed, res_col]
    caught_z = residuals.loc[imbalance & quiet_band & ~missed, res_col]
    print(
        f"{res_col:<32} missed median={missed_z.median():6.2f} | correctly-caught median={caught_z.median():6.2f} "
        f"| healthy p95={p95:6.2f} | missed above p95={100 * (missed_z > p95).mean():5.1f}%"
    )

print("\nRMS of missed rows vs all imbalance:")
print(pd.Series(rms[missed]).describe().to_string())
print("\nMachine-type mix of missed rows vs all imbalance:")
print(pd.crosstab(meta.loc[missed, "machine_type"], columns="missed", normalize="columns").to_string())
print(pd.crosstab(meta.loc[imbalance, "machine_type"], columns="all", normalize="columns").to_string())
print("\nSensor mount of missed rows:")
print(meta.loc[missed, "sensor_mount"].value_counts(normalize=True).to_string())
