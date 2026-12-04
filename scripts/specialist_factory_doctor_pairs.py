#!/usr/bin/env python
"""Healthy-vs-fault binary specialists for Factory Doctor.

54% of the stack's genuine errors are healthy<->imbalance, and ~86% are
fault<->healthy.  A 5-way softmax splits capacity across all classes; this
script trains a dedicated binary expert for the exact failure pair, on
machine-conditional residual features, and re-allocates ONLY the probability
mass between the two classes of the pair:

    mass        = base_p[healthy] + base_p[fault]
    new_p[f]    = mass * specialist_P(fault)
    new_p[h]    = mass * (1 - specialist_P(fault))

Everything else is untouched.  Base probabilities come from the fold-isolated
refined CatBoost run; the specialist itself is trained per outer fold on that
fold's two-class training rows only, with the residualizer fitted on that
fold's healthy rows only.  The adjusted OOF is therefore still honest and can
be evaluated directly or added to the stack as another source.

Smoke:
    .venv\\Scripts\\python.exe scripts\\specialist_factory_doctor_pairs.py --smoke --fresh --run-dir artifacts\\factory_doctor\\smoke_specialist

Full:
    .venv\\Scripts\\python.exe scripts\\specialist_factory_doctor_pairs.py --pairs healthy:imbalance,healthy:bearing_fault,healthy:misalignment --run-dir artifacts\\factory_doctor\\run_specialist --fresh
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from ml_engine.features.factory_doctor_residual import HealthyResidualizer  # noqa: E402
from train_factory_doctor import (  # noqa: E402
    DEFAULT_CONFIG,
    bootstrap_macro_f1_ci,
    build_splits,
    compute_metrics,
    load_competition_config,
    load_tables,
)
from pilot_factory_doctor_v3 import sha256_file, utc_now, write_json  # noqa: E402

LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="artifacts/factory_doctor/run_specialist")
    parser.add_argument("--pairs", default="healthy:imbalance")
    parser.add_argument("--base-run", default="artifacts/factory_doctor/run_refine_res")
    parser.add_argument("--features-cache", default="artifacts/factory_doctor/run_refine/cache")
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--early-stopping", type=int, default=120)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    return parser.parse_args()


def build_binary(args: argparse.Namespace, iterations: int):
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=int(iterations),
        learning_rate=float(args.learning_rate),
        num_leaves=int(args.num_leaves),
        reg_lambda=5.0,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=42,
        n_jobs=int(args.threads),
        verbose=-1,
    )


def adjust_probabilities(base: np.ndarray, healthy_index: int, fault_index: int, fault_prob: np.ndarray) -> np.ndarray:
    adjusted = base.copy()
    mass = base[:, healthy_index] + base[:, fault_index]
    adjusted[:, fault_index] = mass * fault_prob
    adjusted[:, healthy_index] = mass * (1.0 - fault_prob)
    adjusted /= adjusted.sum(axis=1, keepdims=True)
    return adjusted


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    if args.fresh and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    competition = load_competition_config(DEFAULT_CONFIG)
    train_meta, test_meta, _, sample = load_tables(competition)
    y = train_meta[competition.target_column].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    train_features = pd.read_parquet(Path(args.features_cache) / "features_train_v2v3.parquet")
    test_features = pd.read_parquet(Path(args.features_cache) / "features_test_v2v3.parquet")
    base_oof = np.load(Path(args.base_run) / "oof_probs.npy")
    base_test = np.load(Path(args.base_run) / "test_probs.npy")
    if base_oof.shape != (len(y), len(LABELS)):
        raise RuntimeError("Base OOF shape mismatch")

    if args.smoke:
        args.iterations = min(args.iterations, 120)
        args.early_stopping = min(args.early_stopping, 25)

    folds, assignment = build_splits(y, 5, competition.seed)
    reference = REPO_ROOT / "artifacts/factory_doctor/run_prod_v2/splits.npz"
    if reference.exists():
        ref = np.load(reference)["fold_assignment"]
        if not np.array_equal(ref, assignment):
            raise RuntimeError("Specialist folds do not match the shared splits")

    base_metrics = compute_metrics(y, base_oof, LABELS)
    print(f"base OOF macro-F1={base_metrics['macro_f1']:.5f}")

    for pair in args.pairs.split(","):
        healthy_name, fault_name = pair.strip().split(":")
        if healthy_name != "healthy" or fault_name not in LABELS or fault_name == "healthy":
            raise ValueError(f"Unsupported pair: {pair}")
        healthy_index = LABELS.index("healthy")
        fault_index = LABELS.index(fault_name)
        pair_dir = run_dir / f"healthy_vs_{fault_name}"
        pair_dir.mkdir(exist_ok=True)

        # Shuffled-target gate for the specialist: binary AUC must stay near
        # chance when the pair labels are permuted.
        train_index, val_index = folds[0]
        pair_mask = (y == healthy_index) | (y == fault_index)
        gate_rows = train_index[pair_mask[train_index]]
        gate_y = (y[gate_rows] == fault_index).astype(int)
        rng = np.random.default_rng(1234)
        shuffled = gate_y.copy()
        rng.shuffle(shuffled)
        gate_model = build_binary(args, 150)
        gate_model.fit(train_features.iloc[gate_rows], shuffled)
        gate_auc = roc_auc_score(
            (y[val_index[pair_mask[val_index]]] == fault_index).astype(int),
            gate_model.predict_proba(train_features.iloc[val_index[pair_mask[val_index]]])[:, 1],
        )
        print(f"[{pair}] permutation AUC={gate_auc:.4f} (must be < 0.65)")
        if gate_auc > 0.65:
            raise RuntimeError("Specialist permutation gate failed")
        del gate_model
        gc.collect()

        oof_fault_prob = np.zeros(len(y), dtype=np.float64)
        test_fault_probs: list[np.ndarray] = []
        for fold_index, (train_index, val_index) in enumerate(folds):
            checkpoint = pair_dir / f"fold_{fold_index}_scores.npz"
            if checkpoint.exists():
                saved = np.load(checkpoint)
                oof_fault_prob[val_index] = saved["val"]
                test_fault_probs.append(saved["test"])
                print(f"[{pair}][fold {fold_index}] resumed")
                continue
            started = time.perf_counter()
            residualizer = HealthyResidualizer()
            healthy_mask = np.zeros(len(y), dtype=bool)
            healthy_mask[train_index] = y[train_index] == healthy_index
            residualizer.fit(train_features, train_meta, healthy_mask)
            fold_train = pd.concat(
                [train_features, residualizer.transform(train_features, train_meta)], axis=1
            )
            fold_test = pd.concat(
                [test_features, residualizer.transform(test_features, test_meta)], axis=1
            )

            rows = train_index[pair_mask[train_index]]
            binary_y = (y[rows] == fault_index).astype(int)
            inner_train, inner_val = train_test_split(
                np.arange(len(rows)),
                test_size=0.12,
                stratify=binary_y,
                random_state=competition.seed + fold_index,
            )
            probe = build_binary(args, args.iterations)
            probe.fit(
                fold_train.iloc[rows[inner_train]],
                binary_y[inner_train],
                eval_set=[(fold_train.iloc[rows[inner_val]], binary_y[inner_val])],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(int(args.early_stopping), verbose=False)],
            )
            best_iterations = max(1, int(probe.best_iteration_ or args.iterations))
            del probe
            model = build_binary(args, best_iterations)
            model.fit(fold_train.iloc[rows], binary_y)

            val_probs = model.predict_proba(fold_train.iloc[val_index])[:, 1]
            test_probs = model.predict_proba(fold_test)[:, 1]
            oof_fault_prob[val_index] = val_probs
            test_fault_probs.append(test_probs)
            pair_val = pair_mask[val_index]
            auc = roc_auc_score((y[val_index[pair_val]] == fault_index).astype(int), val_probs[pair_val])
            print(
                f"[{pair}][fold {fold_index}] trees={best_iterations} pair AUC={auc:.4f} "
                f"| {time.perf_counter() - started:.1f}s"
            )
            np.savez(checkpoint, val=val_probs, test=test_probs)
            del model, fold_train, fold_test
            gc.collect()

        test_fault_prob = np.mean(np.stack(test_fault_probs), axis=0)
        adjusted_oof = adjust_probabilities(base_oof, healthy_index, fault_index, oof_fault_prob)
        adjusted_test = adjust_probabilities(base_test, healthy_index, fault_index, test_fault_prob)
        metrics = compute_metrics(y, adjusted_oof, LABELS)
        ci = bootstrap_macro_f1_ci(y, adjusted_oof.argmax(axis=1), seed=42, iterations=1000)
        pair_mask_all = (y == healthy_index) | (y == fault_index)
        pair_auc = roc_auc_score(
            (y[pair_mask_all] == fault_index).astype(int), oof_fault_prob[pair_mask_all]
        )

        np.save(pair_dir / "oof_probs.npy", adjusted_oof)
        np.save(pair_dir / "test_probs.npy", adjusted_test)
        np.save(pair_dir / "oof_fault_score.npy", oof_fault_prob)
        np.save(pair_dir / "test_fault_score.npy", test_fault_prob)

        submission = sample.copy()
        labels_array = np.asarray(LABELS, dtype=object)
        id_to_label = dict(
            zip(test_meta[competition.id_column].astype(str), labels_array[adjusted_test.argmax(axis=1)])
        )
        submission["label"] = submission[competition.submission_id_column].astype(str).map(id_to_label)
        if submission["label"].isna().any() or len(submission) != 10000:
            raise RuntimeError("Submission validation failed")
        submission.to_csv(pair_dir / "submission.csv", index=False)

        write_json(
            pair_dir / "summary.json",
            {
                "created_at": utc_now(),
                "pair": pair,
                "base_run": args.base_run,
                "pair_auc_oof": float(pair_auc),
                "base_macro_f1": float(base_metrics["macro_f1"]),
                "adjusted_macro_f1": float(metrics["macro_f1"]),
                "delta": float(metrics["macro_f1"] - base_metrics["macro_f1"]),
                "ci95": [float(ci["lower_95"]), float(ci["upper_95"])],
                "submission_sha256": sha256_file(pair_dir / "submission.csv"),
            },
        )
        print("\n" + "=" * 66)
        print(
            f"PAIR {pair} | binary AUC={pair_auc:.4f} | adjusted macro-F1={metrics['macro_f1']:.5f} "
            f"(base {base_metrics['macro_f1']:.5f}, delta {metrics['macro_f1'] - base_metrics['macro_f1']:+.5f})"
        )
        print(f"CI95=[{ci['lower_95']:.5f}, {ci['upper_95']:.5f}]")
        print(f"stack source: {pair_dir / 'oof_probs.npy'},{pair_dir / 'test_probs.npy'}")
        print("=" * 66 + "\n")


if __name__ == "__main__":
    main()
