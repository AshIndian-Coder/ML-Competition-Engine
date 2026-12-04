#!/usr/bin/env python
"""Pilot: CatBoost on the v2, v3 or concatenated v2+v3 features.

This is deliberately a *pilot*, not the production pipeline: it reuses the
production split builder and metrics, but trains one CatBoost per fold with a
fold-internal early-stopping holdout and then refits on the full fold.  The
test set is only transformed and scored, never fitted.

Smoke test (plumbing only):

    .venv\\Scripts\\python.exe scripts\\pilot_factory_doctor_v3.py --smoke --fresh --device cpu

Full pilot (v2+v3 won the 3-seed holdout):

    .venv\\Scripts\\python.exe scripts\\pilot_factory_doctor_v3.py --run-dir artifacts\\factory_doctor\\run_v3_concat --device gpu --feature-set v2v3 --fresh
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ml_engine.features.factory_doctor import FactoryDoctorFeatureExtractor  # noqa: E402
from ml_engine.features.factory_doctor_v3 import FactoryDoctorV3FeatureExtractor  # noqa: E402
from train_factory_doctor import (  # noqa: E402
    DEFAULT_CONFIG,
    bootstrap_macro_f1_ci,
    build_splits,
    compute_metrics,
    load_competition_config,
    load_tables,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="artifacts/factory_doctor/run_v3_pilot")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--feature-set",
        choices=("v2", "v3", "v2v3"),
        default="v2v3",
        help="v2 baseline; v3 order-tracked block; v2v3 concatenates both (best in 3-seed holdout)",
    )
    parser.add_argument(
        "--refine-search",
        type=float,
        default=0.0,
        help="shaft-frequency comb half-width; 0 uses the reported rpm (best in tests)",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.035)
    parser.add_argument("--l2-leaf-reg", type=float, default=5.0)
    parser.add_argument("--early-stopping", type=int, default=150)
    parser.add_argument("--inner-holdout", type=float, default=0.10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def catboost_class():
    from catboost import CatBoostClassifier

    return CatBoostClassifier


def build_catboost(args: argparse.Namespace, iterations: int, cat_features: list[str], verbose: int):
    CatBoostClassifier = catboost_class()
    params = {
        "iterations": int(iterations),
        "depth": int(args.depth),
        "learning_rate": float(args.learning_rate),
        "l2_leaf_reg": float(args.l2_leaf_reg),
        "loss_function": "MultiClass",
        "eval_metric": "TotalF1:average=Macro",
        "custom_metric": ["Accuracy"],
        "boosting_type": "Plain",
        "random_seed": int(getattr(args, "model_seed", 42)),
        "thread_count": int(args.threads),
        "verbose": int(verbose),
        "allow_writing_files": False,
        "border_count": 128,
        "random_strength": 1.0,
        "task_type": "GPU" if args.device == "gpu" else "CPU",
        "cat_features": cat_features,
    }
    if args.device == "gpu":
        params["devices"] = "0"
        params["gpu_ram_part"] = 0.8
    return CatBoostClassifier(**params)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    if args.fresh and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)

    competition = load_competition_config(DEFAULT_CONFIG)
    train_meta, test_meta, bearings, sample = load_tables(competition)
    train_signals = np.load(competition.train_signal_path)
    test_signals = np.load(competition.test_signal_path)
    y = train_meta[competition.target_column].map(
        {label: index for index, label in enumerate(competition.class_labels)}
    ).to_numpy()
    if y.min() < 0:
        raise RuntimeError("Unknown label encountered")

    if args.smoke:
        args.max_rows = args.max_rows or 2000
        args.folds = min(args.folds, 2)
        args.iterations = min(args.iterations, 150)
        args.depth = min(args.depth, 6)
        args.early_stopping = min(args.early_stopping, 30)
    if args.max_rows is not None and args.max_rows < len(train_meta):
        rng = np.random.default_rng(0)
        chosen = []
        for label in range(len(competition.class_labels)):
            indices = np.flatnonzero(y == label)
            take = max(20, int(round(args.max_rows * len(indices) / len(y))))
            chosen.append(rng.choice(indices, size=min(take, len(indices)), replace=False))
        subset = np.sort(np.concatenate(chosen))
        train_meta = train_meta.iloc[subset].reset_index(drop=True)
        train_signals = train_signals[subset]
        y = y[subset]

    folds, assignment = build_splits(y, args.folds, competition.seed)

    # Fold alignment with the production run matters for later stacking.
    reference = REPO_ROOT / "artifacts/factory_doctor/run_prod_v2/splits.npz"
    alignment = None
    if reference.exists() and len(y) == 20000 and args.folds == 5:
        reference_assignment = np.load(reference)["fold_assignment"]
        alignment = float((reference_assignment == assignment).mean())

    print(f"device={args.device} rows={len(y)} folds={len(folds)} features pending")
    print(f"fold alignment vs run_prod_v2: {alignment}")

    cache_dir = run_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    train_cache = cache_dir / f"features_train_{args.feature_set}.parquet"
    test_cache = cache_dir / f"features_test_{args.feature_set}.parquet"
    started = time.perf_counter()
    if not args.no_cache and train_cache.exists() and test_cache.exists():
        train_features = pd.read_parquet(train_cache)
        test_features = pd.read_parquet(test_cache)
        print(f"loaded cached features in {time.perf_counter() - started:.1f}s")
    else:
        def build_features(signals, metadata):
            frames = []
            if args.feature_set in ("v2", "v2v3"):
                extractor_v2 = FactoryDoctorFeatureExtractor()
                extractor_v2.fit(signals, metadata, bearings)
                frames.append(extractor_v2.transform(signals, metadata, bearings))
            if args.feature_set in ("v3", "v2v3"):
                extractor_v3 = FactoryDoctorV3FeatureExtractor(refine_search=args.refine_search)
                extractor_v3.fit(signals, metadata, bearings)
                frame_v3 = extractor_v3.transform(signals, metadata, bearings)
                if args.feature_set == "v3":
                    frames.append(frame_v3)
                else:
                    # Keep only the v3 numeric block; v2 already carries the
                    # metadata columns and one-hot categoricals.
                    keep = [
                        column
                        for column in frame_v3.columns
                        if column not in FactoryDoctorV3FeatureExtractor.categorical_metadata_columns
                        and column not in FactoryDoctorV3FeatureExtractor.numerical_metadata_columns
                    ]
                    renamed = frame_v3[keep].copy()
                    renamed.columns = [f"v3_{column}" for column in renamed.columns]
                    frames.append(renamed)
            return pd.concat(frames, axis=1)

        started = time.perf_counter()
        train_features = build_features(train_signals, train_meta)
        print(f"train features: {train_features.shape} in {time.perf_counter() - started:.1f}s")
        started = time.perf_counter()
        test_features = build_features(test_signals, test_meta)
        print(f"test features: {test_features.shape} in {time.perf_counter() - started:.1f}s")
        if not args.no_cache:
            train_features.to_parquet(train_cache, index=False)
            test_features.to_parquet(test_cache, index=False)

    # v2 one-hot encodes the categorical metadata, so CatBoost needs no
    # categorical declaration; v3 passes the raw columns and lets CatBoost
    # handle them with ordered target statistics.
    cat_features = (
        list(FactoryDoctorV3FeatureExtractor.categorical_metadata_columns)
        if args.feature_set == "v3"
        else []
    )
    missing = [column for column in cat_features if column not in train_features.columns]
    if missing:
        raise RuntimeError(f"categorical columns missing from features: {missing}")

    class_count = len(competition.class_labels)
    oof = np.zeros((len(y), class_count), dtype=np.float64)
    test_probabilities: list[np.ndarray] = []
    fold_reports: dict[str, dict] = {}
    for fold_index, (train_index, val_index) in enumerate(folds):
        fold_started = time.perf_counter()
        checkpoint_probs = run_dir / f"fold_{fold_index}_val_probs.npy"
        checkpoint_test = run_dir / f"fold_{fold_index}_test_probs.npy"
        checkpoint_report = run_dir / f"fold_{fold_index}_report.json"
        if checkpoint_probs.exists() and checkpoint_test.exists() and checkpoint_report.exists():
            saved = np.load(checkpoint_probs)
            if saved.shape[0] != len(val_index):
                raise RuntimeError(
                    f"fold {fold_index} checkpoint has {saved.shape[0]} rows, expected {len(val_index)}"
                )
            oof[val_index] = saved
            test_probabilities.append(np.load(checkpoint_test))
            fold_reports[str(fold_index)] = json.loads(checkpoint_report.read_text(encoding="utf-8"))
            print(f"[fold {fold_index}] resumed from checkpoint")
            continue
        relative = np.arange(len(train_index))
        inner_train, inner_val = train_test_split(
            relative,
            test_size=args.inner_holdout,
            stratify=y[train_index],
            random_state=competition.seed + fold_index,
            shuffle=True,
        )
        probe = build_catboost(args, args.iterations, cat_features, args.log_every)
        probe.fit(
            train_features.iloc[train_index[inner_train]],
            y[train_index[inner_train]],
            eval_set=(
                train_features.iloc[train_index[inner_val]],
                y[train_index[inner_val]],
            ),
            use_best_model=True,
            early_stopping_rounds=int(args.early_stopping),
        )
        best_iterations = max(1, int(probe.tree_count_))
        inner_score = f1_score(
            y[train_index[inner_val]],
            probe.predict(train_features.iloc[train_index[inner_val]]).astype(int),
            average="macro",
        )
        print(
            f"[fold {fold_index}] probe trees={best_iterations} inner_macroF1={inner_score:.5f}"
        )
        del probe
        gc.collect()

        final = build_catboost(args, best_iterations, cat_features, 0)
        final.fit(train_features.iloc[train_index], y[train_index], use_best_model=False)
        oof[val_index] = final.predict_proba(train_features.iloc[val_index])
        test_probabilities.append(final.predict_proba(test_features))
        fold_score = f1_score(
            y[val_index], oof[val_index].argmax(axis=1), average="macro"
        )
        print(f"[fold {fold_index}] OOF macroF1={fold_score:.5f} | {time.perf_counter() - fold_started:.1f}s")
        fold_reports[str(fold_index)] = {
            "trees": best_iterations,
            "inner_macro_f1": float(inner_score),
            "oof_macro_f1": float(fold_score),
        }
        np.save(checkpoint_probs, oof[val_index])
        np.save(checkpoint_test, test_probabilities[-1])
        write_json(checkpoint_report, fold_reports[str(fold_index)])
        del final
        gc.collect()

    metrics = compute_metrics(y, oof, competition.class_labels, include_confusion=True)
    predictions = oof.argmax(axis=1)
    ci = bootstrap_macro_f1_ci(y, predictions, seed=42, iterations=2000)
    ci_low, ci_high = ci["lower_95"], ci["upper_95"]
    test_probability = np.mean(np.stack(test_probabilities, axis=0), axis=0)
    test_probability /= test_probability.sum(axis=1, keepdims=True)

    # Quiet-quartile error: the diagnostic that tells us whether v3 fixes the
    # low-severity rows or whether the overlap is irreducible.
    rms = train_features["rms"].to_numpy()
    quartile_error = {}
    for label_index, label in enumerate(competition.class_labels):
        mask = y == label_index
        quartiles = pd.qcut(rms[mask], 4, labels=False, duplicates="drop")
        errors = (predictions[mask] != label_index).astype(float)
        quartile_error[label] = [
            float(errors[quartiles == quartile].mean()) if (quartiles == quartile).any() else None
            for quartile in range(4)
        ]

    label_map = np.array(competition.class_labels, dtype=object)
    submission = sample.copy()
    id_to_label = dict(zip(test_meta[competition.id_column].astype(str), label_map[test_probability.argmax(axis=1)]))
    submission["label"] = submission[competition.submission_id_column].astype(str).map(id_to_label)
    if submission["label"].isna().any():
        raise RuntimeError("Submission contains ids without predictions")
    submission_path = run_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    report = {
        "created_at": utc_now(),
        "device": args.device,
        "settings": vars(args),
        "rows": int(len(y)),
        "feature_count": int(train_features.shape[1]),
        "fold_alignment_vs_run_prod_v2": alignment,
        "folds": fold_reports,
        "oof": metrics,
        "oof_ci95": [float(ci_low), float(ci_high)],
        "quiet_quartile_error": quartile_error,
        "submission": {
            "path": str(submission_path),
            "sha256": sha256_file(submission_path),
            "label_distribution": submission["label"].value_counts().to_dict(),
        },
    }
    write_json(run_dir / "summary.json", report)
    np.save(run_dir / "oof_probs.npy", oof)
    np.save(run_dir / "test_probs.npy", test_probability)

    print("\n" + "=" * 70)
    print(f"{args.feature_set.upper()} PILOT OOF macro-F1 = {metrics['macro_f1']:.5f} | CI=[{ci_low:.5f}, {ci_high:.5f}]")
    print(f"accuracy={metrics['accuracy']:.5f} | min recall={metrics['min_class_recall']:.5f} | FN={metrics['total_false_negatives']}")
    for label in competition.class_labels:
        row = metrics["per_class"][label]
        print(f"  {label:<15} recall={row['recall']:.4f} precision={row['precision']:.4f} f1={row['f1']:.4f} FN={row['false_negative']}")
    print("quiet-quartile error (Q0 quietest -> Q3 loudest):")
    for label, values in quartile_error.items():
        print(f"  {label:<15} " + "  ".join("n/a" if v is None else f"{v:.3f}" for v in values))
    print(f"submission: {submission_path} | sha256={report['submission']['sha256']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
