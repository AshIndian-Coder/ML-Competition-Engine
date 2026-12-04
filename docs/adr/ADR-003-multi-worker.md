# ADR-003: Offline Multi-Worker Exchange and Prediction-Level Ensembling

## Status
Accepted (v1.3)

## Context
Kaggle notebooks frequently run with internet disabled in competition environments and cannot connect to a persistent central tracking server. Furthermore, combining heterogeneous model families (LightGBM, CatBoost, XGBoost, 1D-CNN, ResNet) cannot be done via parameter weight averaging.

## Decision
1. Use offline directory/ZIP packages (`worker_packages/outgoing/` and `worker_packages/incoming/`) protected by `checksums.sha256` and bundling `ml_engine_src.zip` for zero-network execution.
2. Standardize all model outputs into sample-ID-aligned, canonically ordered OOF and test prediction Parquet tables, combining models exclusively at the prediction level (`mean`, `weighted`, `rank_average`, `stacking`).

## Consequences
- Resilient offline execution across HP Victus local hardware and Kaggle sessions.
- Auditable, idempotent result import with strict rejection of tampered or split-incompatible artifacts.
