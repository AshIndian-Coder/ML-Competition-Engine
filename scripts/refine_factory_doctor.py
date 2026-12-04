#!/usr/bin/env python
"""Self-training + confident-learning refinement for Factory Doctor.

Builds on the v2v3 feature representation and adds the two remaining levers:

* ``--clean-labels``: inside every outer training fold, an inner K-fold CV
  produces inner-OOF probabilities.  Rows whose true-label probability is
  below ``--clean-true-prob`` while another class is above
  ``--clean-other-prob`` are treated as likely label noise (the problem
  statement discloses ~1%) and dropped from that fold's training data.
* ``--pseudo-label``: the fold's base model predicts the test set; rows with
  max probability >= ``--pseudo-threshold`` are added to the final fit with
  weight ``--pseudo-weight`` (capped per class).

Honesty protocol
----------------
* The same five outer folds as run_cnn/run_prod_v2, created before fitting.
* Outer validation rows are never used for the probe, inner CV, cleaning,
  pseudo-label selection, early stopping, or the final fit.
* Test rows are used only as *unlabeled* inputs for prediction/pseudo-labels.
* A shuffled-target gate trains fold 0 on permuted labels and must score near
  chance; a DummyClassifier gate is reported.
* Per-fold checkpoints (val/test probabilities + report) allow resume.

This script supersedes the plain v2v3 pilot: with both levers off it is the
same model.  Its OOF/test probabilities are fold-aligned for
``stack_factory_doctor_models.py``.

Smoke (plumbing only):

    .venv\\Scripts\\python.exe scripts\\refine_factory_doctor.py --smoke --fresh --device cpu --run-dir artifacts\\factory_doctor\\smoke_refine

Full GPU run:

    .venv\\Scripts\\python.exe scripts\\refine_factory_doctor.py --run-dir artifacts\\factory_doctor\\run_refine --device gpu --feature-set v2v3 --clean-labels --pseudo-label --fresh
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from ml_engine.features.factory_doctor import FactoryDoctorFeatureExtractor  # noqa: E402
from ml_engine.features.factory_doctor_augment import synthesize_low_severity_faults  # noqa: E402
from ml_engine.features.factory_doctor_residual import HealthyResidualizer  # noqa: E402
from ml_engine.features.factory_doctor_v3 import FactoryDoctorV3FeatureExtractor  # noqa: E402
from train_factory_doctor import (  # noqa: E402
    DEFAULT_CONFIG,
    apply_class_bias,
    bootstrap_macro_f1_ci,
    build_splits,
    compute_metrics,
    load_competition_config,
    load_tables,
    nested_bias_evaluation,
    tune_class_bias,
)
from pilot_factory_doctor_v3 import build_catboost, sha256_file, utc_now, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="artifacts/factory_doctor/run_refine")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--feature-set", choices=("v2", "v3", "v2v3"), default="v2v3")
    parser.add_argument("--refine-search", type=float, default=0.0)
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
    parser.add_argument("--clean-labels", action="store_true")
    parser.add_argument("--inner-cv", type=int, default=3)
    parser.add_argument("--clean-true-prob", type=float, default=0.02)
    parser.add_argument("--clean-other-prob", type=float, default=0.95)
    parser.add_argument("--pseudo-label", action="store_true")
    parser.add_argument("--pseudo-threshold", type=float, default=0.99)
    parser.add_argument("--pseudo-weight", type=float, default=0.5)
    parser.add_argument("--pseudo-max-per-class", type=int, default=2500)
    parser.add_argument("--pseudo-rounds", type=int, default=1)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--residual-features", action="store_true")
    parser.add_argument("--augment-faults", action="store_true")
    parser.add_argument("--augment-per-class", type=int, default=2000)
    parser.add_argument("--permutation-iterations", type=int, default=200)
    return parser.parse_args()


def build_features(signals, metadata, bearings, args):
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


def confident_learning_mask(
    inner_oof: np.ndarray,
    y_inner: np.ndarray,
    true_prob_max: float,
    other_prob_min: float,
) -> np.ndarray:
    """Boolean mask of rows to KEEP (True = keep)."""
    true_prob = inner_oof[np.arange(len(y_inner)), y_inner]
    other = inner_oof.copy()
    other[np.arange(len(y_inner)), y_inner] = -1.0
    other_prob = other.max(axis=1)
    drop = (true_prob < true_prob_max) & (other_prob > other_prob_min)
    return ~drop


def select_pseudo_labels(
    test_probs: np.ndarray,
    threshold: float,
    max_per_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (row indices, labels) of confident test predictions."""
    confidence = test_probs.max(axis=1)
    labels = test_probs.argmax(axis=1)
    chosen_rows: list[np.ndarray] = []
    chosen_labels: list[np.ndarray] = []
    for class_index in range(test_probs.shape[1]):
        candidates = np.flatnonzero((labels == class_index) & (confidence >= threshold))
        if len(candidates) == 0:
            continue
        if len(candidates) > max_per_class:
            order = np.argsort(-confidence[candidates])[:max_per_class]
            candidates = candidates[order]
        chosen_rows.append(candidates)
        chosen_labels.append(np.full(len(candidates), class_index, dtype=np.int64))
    if not chosen_rows:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(chosen_rows), np.concatenate(chosen_labels)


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
        args.inner_cv = min(args.inner_cv, 2)
        args.permutation_iterations = min(args.permutation_iterations, 60)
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
    reference = REPO_ROOT / "artifacts/factory_doctor/run_prod_v2/splits.npz"
    alignment = None
    if reference.exists() and len(y) == 20000 and args.folds == 5:
        reference_assignment = np.load(reference)["fold_assignment"]
        alignment = float((reference_assignment == assignment).mean())
        if alignment < 1.0:
            raise RuntimeError(f"Refine folds do not match run_prod_v2: {alignment}")

    print(
        f"device={args.device} rows={len(y)} folds={len(folds)} "
        f"clean={args.clean_labels} pseudo={args.pseudo_label} | fold alignment={alignment}"
    )

    cache_dir = run_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    train_cache = cache_dir / f"features_train_{args.feature_set}.parquet"
    test_cache = cache_dir / f"features_test_{args.feature_set}.parquet"
    if not args.no_cache and train_cache.exists() and test_cache.exists():
        train_features = pd.read_parquet(train_cache)
        test_features = pd.read_parquet(test_cache)
        print(f"loaded cached features {train_features.shape} / {test_features.shape}")
    else:
        started = time.perf_counter()
        train_features = build_features(train_signals, train_meta, bearings, args)
        print(f"train features: {train_features.shape} in {time.perf_counter() - started:.1f}s")
        started = time.perf_counter()
        test_features = build_features(test_signals, test_meta, bearings, args)
        print(f"test features: {test_features.shape} in {time.perf_counter() - started:.1f}s")
        if not args.no_cache:
            train_features.to_parquet(train_cache, index=False)
            test_features.to_parquet(test_cache, index=False)

    cat_features = (
        list(FactoryDoctorV3FeatureExtractor.categorical_metadata_columns)
        if args.feature_set == "v3"
        else []
    )
    class_count = len(competition.class_labels)

    # ---- hard gates -----------------------------------------------------
    dummy = DummyClassifier(strategy="prior")
    dummy_oof = np.zeros((len(y), class_count))
    for train_index, val_index in folds:
        dummy.fit(np.zeros((len(train_index), 1)), y[train_index])
        dummy_oof[val_index] = dummy.predict_proba(np.zeros((len(val_index), 1)))
    dummy_score = f1_score(y, dummy_oof.argmax(axis=1), average="macro")
    print(f"DUMMY fold-prior macro-F1={dummy_score:.5f}")

    rng = np.random.default_rng(competition.seed + 9001)
    shuffled_y = y.copy()
    rng.shuffle(shuffled_y)
    perm_train, perm_val = folds[0]
    permutation_model = build_catboost(args, args.permutation_iterations, cat_features, 0)
    permutation_model.fit(train_features.iloc[perm_train], shuffled_y[perm_train], use_best_model=False)
    permutation_probs = permutation_model.predict_proba(train_features.iloc[perm_val])
    permutation_score = f1_score(
        y[perm_val], permutation_probs.argmax(axis=1), labels=np.arange(class_count), average="macro"
    )
    permutation_threshold = max(0.35, dummy_score + 0.12)
    print(f"PERMUTATION macro-F1={permutation_score:.5f} | hard threshold={permutation_threshold:.5f}")
    if permutation_score > permutation_threshold:
        raise RuntimeError("Permutation gate failed; investigate leakage before training")
    del permutation_model
    gc.collect()

    # ---- outer folds ----------------------------------------------------
    oof = np.zeros((len(y), class_count), dtype=np.float64)
    test_probabilities: list[np.ndarray] = []
    fold_reports: dict[str, dict] = {}
    base_train_features = train_features
    base_test_features = test_features
    healthy_index = list(competition.class_labels).index("healthy")
    for fold_index, (train_index, val_index) in enumerate(folds):
        fold_started = time.perf_counter()
        checkpoint_probs = run_dir / f"fold_{fold_index}_val_probs.npy"
        checkpoint_test = run_dir / f"fold_{fold_index}_test_probs.npy"
        checkpoint_report = run_dir / f"fold_{fold_index}_report.json"
        if checkpoint_probs.exists() and checkpoint_test.exists() and checkpoint_report.exists():
            saved = np.load(checkpoint_probs)
            if saved.shape[0] != len(val_index):
                raise RuntimeError(f"fold {fold_index} checkpoint shape mismatch; use --fresh")
            oof[val_index] = saved
            test_probabilities.append(np.load(checkpoint_test))
            fold_reports[str(fold_index)] = json.loads(checkpoint_report.read_text(encoding="utf-8"))
            print(f"[fold {fold_index}] resumed from checkpoint")
            continue

        train_features = base_train_features
        test_features = base_test_features
        if args.residual_features:
            healthy_mask = np.zeros(len(y), dtype=bool)
            healthy_mask[train_index] = y[train_index] == healthy_index
            residualizer = HealthyResidualizer()
            residualizer.fit(base_train_features, train_meta, healthy_mask)
            train_features = pd.concat(
                [base_train_features, residualizer.transform(base_train_features, train_meta)],
                axis=1,
            )
            test_features = pd.concat(
                [base_test_features, residualizer.transform(base_test_features, test_meta)],
                axis=1,
            )
            print(f"[fold {fold_index}] residual features: {train_features.shape[1]} columns")

        # Optional physics-guided augmentation: synthesize quiet imbalance /
        # misalignment examples from THIS fold's healthy rows only.  The new
        # rows are appended to the fold's training data; validation is never
        # augmented.  y_fold mirrors y with the synthetic labels appended.
        y_fold = y
        if args.augment_faults:
            healthy_rows = train_index[y[train_index] == healthy_index]
            aug_rng = np.random.default_rng(competition.seed + 5000 + fold_index)
            aug_signals, aug_labels, aug_meta = synthesize_low_severity_faults(
                train_signals[healthy_rows],
                train_meta.iloc[healthy_rows].reset_index(drop=True),
                per_class=args.augment_per_class,
                rng=aug_rng,
            )
            aug_features = build_features(aug_signals, aug_meta, bearings, args)
            if args.residual_features:
                aug_features = pd.concat(
                    [aug_features, residualizer.transform(aug_features, aug_meta)], axis=1
                )
            train_features = pd.concat([train_features, aug_features], axis=0, ignore_index=True)
            y_fold = np.concatenate([y, aug_labels])
            train_index = np.concatenate(
                [train_index, np.arange(len(y), len(y_fold), dtype=np.int64)]
            )
            print(
                f"[fold {fold_index}] augmented with {len(aug_labels)} synthetic quiet-fault rows "
                f"(imbalance={int((aug_labels == 2).sum())}, misalignment={int((aug_labels == 4).sum())})"
            )
            del aug_signals, aug_features

        # 1. inner-holdout probe for tree count (outer train only).
        # Early stopping is scored on NATURAL rows only: synthetic quiet
        # faults have a different difficulty distribution and must not steer
        # model selection.  Synthetic rows always join the inner training set.
        natural_positions = np.flatnonzero(train_index < len(y))
        synthetic_positions = np.flatnonzero(train_index >= len(y))
        inner_train_natural, inner_val = train_test_split(
            natural_positions,
            test_size=args.inner_holdout,
            stratify=y_fold[train_index[natural_positions]],
            random_state=competition.seed + fold_index,
            shuffle=True,
        )
        inner_train = np.concatenate([inner_train_natural, synthetic_positions])
        probe = build_catboost(args, args.iterations, cat_features, args.log_every)
        probe.fit(
            train_features.iloc[train_index[inner_train]],
            y_fold[train_index[inner_train]],
            eval_set=(
                train_features.iloc[train_index[inner_val]],
                y_fold[train_index[inner_val]],
            ),
            use_best_model=True,
            early_stopping_rounds=int(args.early_stopping),
        )
        best_iterations = max(1, int(probe.tree_count_))
        inner_score = f1_score(
            y_fold[train_index[inner_val]],
            probe.predict(train_features.iloc[train_index[inner_val]]).astype(int),
            average="macro",
        )
        print(f"[fold {fold_index}] probe trees={best_iterations} inner_macroF1={inner_score:.5f}")
        del probe
        gc.collect()

        # 2. optional confident-learning cleaning via inner CV (outer train only).
        keep_mask = np.ones(len(train_index), dtype=bool)
        dropped = 0
        if args.clean_labels:
            inner_oof = np.zeros((len(train_index), class_count), dtype=np.float64)
            inner_cv = StratifiedKFold(
                n_splits=args.inner_cv, shuffle=True, random_state=competition.seed + 1000 + fold_index
            )
            for inner_tr, inner_va in inner_cv.split(np.zeros(len(train_index)), y_fold[train_index]):
                inner_model = build_catboost(args, best_iterations, cat_features, 0)
                inner_model.fit(
                    train_features.iloc[train_index[inner_tr]],
                    y_fold[train_index[inner_tr]],
                    use_best_model=False,
                )
                inner_oof[inner_va] = inner_model.predict_proba(
                    train_features.iloc[train_index[inner_va]]
                )
                del inner_model
                gc.collect()
            keep_mask = confident_learning_mask(
                inner_oof, y_fold[train_index], args.clean_true_prob, args.clean_other_prob
            )
            # Never clean away synthetic rows: quiet synthetic faults are
            # *supposed* to look almost healthy, so the noise rule would
            # otherwise delete exactly the examples we just added.
            keep_mask[train_index >= len(y)] = True
            dropped = int((~keep_mask).sum())
            print(f"[fold {fold_index}] confident-learning dropped {dropped}/{len(train_index)} rows")

        cleaned_index = train_index[keep_mask]

        # 3. base model on cleaned outer train.
        model = build_catboost(args, best_iterations, cat_features, 0)
        model.fit(train_features.iloc[cleaned_index], y_fold[cleaned_index], use_best_model=False)

        # 4. optional test self-training, one or more rounds.  Each round
        # re-selects confident test rows using the current model and refits.
        rounds = max(1, args.pseudo_rounds) if args.pseudo_label else 0
        pseudo_rows = np.empty(0, dtype=np.int64)
        pseudo_labels = np.empty(0, dtype=np.int64)
        round_sizes: list[int] = []
        for round_index in range(rounds):
            round_test_probs = model.predict_proba(test_features)
            pseudo_rows, pseudo_labels = select_pseudo_labels(
                round_test_probs, args.pseudo_threshold, args.pseudo_max_per_class
            )
            round_sizes.append(int(len(pseudo_rows)))
            print(
                f"[fold {fold_index}] pseudo round {round_index + 1}/{rounds}: "
                f"{len(pseudo_rows)} rows (threshold={args.pseudo_threshold}, weight={args.pseudo_weight})"
            )
            if len(pseudo_rows) == 0:
                break
            final_features = pd.concat(
                [train_features.iloc[cleaned_index], test_features.iloc[pseudo_rows]], axis=0
            )
            final_y = np.concatenate([y_fold[cleaned_index], pseudo_labels])
            sample_weight = np.concatenate(
                [
                    np.ones(len(cleaned_index), dtype=np.float64),
                    np.full(len(pseudo_rows), args.pseudo_weight, dtype=np.float64),
                ]
            )
            del model
            gc.collect()
            model = build_catboost(args, best_iterations, cat_features, 0)
            model.fit(final_features, final_y, sample_weight=sample_weight, use_best_model=False)
            del final_features, final_y, sample_weight
            gc.collect()

        final = model

        oof[val_index] = final.predict_proba(train_features.iloc[val_index])
        test_probabilities.append(final.predict_proba(test_features))
        fold_score = f1_score(y[val_index], oof[val_index].argmax(axis=1), average="macro")
        print(f"[fold {fold_index}] OOF macroF1={fold_score:.5f} | {time.perf_counter() - fold_started:.1f}s")
        fold_reports[str(fold_index)] = {
            "trees": best_iterations,
            "inner_macro_f1": float(inner_score),
            "oof_macro_f1": float(fold_score),
            "cleaned_rows_dropped": dropped,
            "pseudo_rows": int(len(pseudo_rows)),
            "pseudo_round_sizes": round_sizes,
            "pseudo_label_distribution": (
                {int(k): int(v) for k, v in zip(*np.unique(pseudo_labels, return_counts=True))}
                if len(pseudo_rows)
                else {}
            ),
        }
        np.save(checkpoint_probs, oof[val_index])
        np.save(checkpoint_test, test_probabilities[-1])
        write_json(checkpoint_report, fold_reports[str(fold_index)])
        del final
        gc.collect()

    # ---- evaluation + artifacts ----------------------------------------
    # Fold-local augmented/residual frames are no longer needed; restore the
    # natural feature frame for the diagnostics below.
    train_features = base_train_features
    test_features = base_test_features
    untuned = compute_metrics(y, oof, competition.class_labels, include_confusion=True)
    nested = nested_bias_evaluation(oof, y, assignment, competition.class_labels, recall_floor=0.0)
    final_tuning = tune_class_bias(oof, y, class_count, recall_floor=0.0)
    improvement = float(nested["metrics"]["macro_f1"] - untuned["macro_f1"])
    strategy = "tuned" if improvement > 1e-5 else "untuned"
    bias = np.asarray(final_tuning["bias"]) if strategy == "tuned" else np.zeros(class_count)
    honest_predictions = np.asarray(nested["predictions"]) if strategy == "tuned" else oof.argmax(axis=1)
    honest_metrics = dict(nested["metrics"] if strategy == "tuned" else untuned)
    ci = bootstrap_macro_f1_ci(y, honest_predictions, seed=42, iterations=2000)
    honest_metrics["bootstrap_macro_f1"] = ci
    if not args.smoke and honest_metrics["macro_f1"] < dummy_score + 0.05:
        raise RuntimeError("Model does not clear the dummy hard gate")

    test_probability = np.mean(np.stack(test_probabilities, axis=0), axis=0)
    test_probability /= test_probability.sum(axis=1, keepdims=True)

    rms = train_features["rms"].to_numpy()
    quartile_error = {}
    for label_index, label in enumerate(competition.class_labels):
        mask = y == label_index
        quartiles = pd.qcut(rms[mask], 4, labels=False, duplicates="drop")
        errors = (honest_predictions[mask] != label_index).astype(float)
        quartile_error[label] = [
            float(errors[quartiles == quartile].mean()) if (quartiles == quartile).any() else None
            for quartile in range(4)
        ]

    test_predictions = (
        apply_class_bias(test_probability, bias) if strategy == "tuned" else test_probability.argmax(axis=1)
    )
    label_map = np.array(competition.class_labels, dtype=object)
    submission = sample.copy()
    id_to_label = dict(zip(test_meta[competition.id_column].astype(str), label_map[test_predictions]))
    submission["label"] = submission[competition.submission_id_column].astype(str).map(id_to_label)
    if submission["label"].isna().any() or len(submission) != 10000:
        raise RuntimeError("Submission validation failed")
    submission_path = run_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    report = {
        "created_at": utc_now(),
        "device": args.device,
        "settings": vars(args),
        "rows": int(len(y)),
        "feature_count": int(train_features.shape[1]),
        "fold_alignment_vs_run_prod_v2": alignment,
        "dummy_macro_f1": float(dummy_score),
        "permutation": {"macro_f1": float(permutation_score), "threshold": float(permutation_threshold), "passed": True},
        "folds": fold_reports,
        "untuned": untuned,
        "nested_tuned": nested["metrics"],
        "selected_strategy": strategy,
        "selected_bias": bias.tolist(),
        "honest_metrics": honest_metrics,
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
    print(
        f"REFINE {args.feature_set.upper()} OOF macro-F1 = {honest_metrics['macro_f1']:.5f} "
        f"| untuned={untuned['macro_f1']:.5f} | strategy={strategy}"
    )
    print(f"CI95=[{ci['lower_95']:.5f}, {ci['upper_95']:.5f}] | dummy={dummy_score:.5f} | permutation={permutation_score:.5f}")
    for label in competition.class_labels:
        row = honest_metrics["per_class"][label]
        print(f"  {label:<15} recall={row['recall']:.4f} precision={row['precision']:.4f} f1={row['f1']:.4f} FN={row['false_negative']}")
    print("quiet-quartile error (Q0 quietest -> Q3 loudest):")
    for label, values in quartile_error.items():
        print(f"  {label:<15} " + "  ".join("n/a" if v is None else f"{v:.3f}" for v in values))
    print(f"submission: {submission_path} | sha256={report['submission']['sha256']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
