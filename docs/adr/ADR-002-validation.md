# ADR-002: Persisted Split Manifests and Fold-Scoped Preprocessing

## Status
Accepted (v1.3)

## Context
Independent workers training on randomly regenerated folds produce incompatible out-of-fold predictions that leak training labels when blended. Similarly, fitting imputers, scalers, encoders, or feature interactions on the full dataset leaks validation distributions.

## Decision
1. Generate splits once per run and persist `split_manifest.json` (with `split_hash`), `fold_assignments.parquet`, and `custom_splits/` (for temporal/purged splits).
2. Require every worker package and ensemble candidate to match both `dataset_hash` and `split_hash`.
3. Fit all feature transformers and preprocessors strictly inside each fold's training indices and verify sample counts via `verify_preprocessor_fold_scope()`.

## Consequences
- Guaranteed zero-leakage OOF predictions across arbitrary numbers of local and Kaggle workers.
- Full compatibility for prediction-level blending and stacking.
