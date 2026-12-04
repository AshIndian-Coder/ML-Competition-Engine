#!/usr/bin/env python
"""Leakage-safe, resumable 1D-CNN trainer for Factory Doctor.

Why this script exists
----------------------
The CatBoost physics-feature model plateaus around 0.958 honest OOF macro-F1.
This trainer learns directly from the raw vibration waveform (plus its first
difference), produces fold-isolated OOF predictions, and stacks them with the
existing CatBoost OOF probabilities from ``run_prod_v2``.  The goal is to add
information the hand-engineered features miss, not to leak the target.

Protocol
--------
* Splits are created before any signal normalisation or model fitting.
* Input channels are per-signal z-scored; the transform for a row uses only
  that row, so it cannot leak information across rows, folds, or test.
* Early stopping uses an inner holdout carved out of each training fold.  The
  outer validation fold is never used for model selection.
* After early stopping, the fold model is optionally refit on 100% of that
  fold's training rows for the selected number of epochs (same LR schedule).
* The test set is never used for fitting, early stopping, or selection.
* A shuffled-target permutation gate and a dummy baseline are hard gates.
* OOF class-prior biases are tuned nested (fit on other folds, score the
  held-out fold).
* Every epoch writes an atomic checkpoint (model, optimizer, scaler, RNG) so
  Ctrl+C is safe.  Re-running the exact command resumes from the last epoch.

Usage (from the repository root)
--------------------------------
Smoke test (plumbing only, not a leaderboard estimate)::

    .venv\\Scripts\\python.exe scripts\\train_factory_doctor_cnn.py --smoke --fresh --device gpu

Full run::

    .venv\\Scripts\\python.exe scripts\\train_factory_doctor_cnn.py ^
        --run-dir artifacts\\factory_doctor\\run_cnn --device gpu

Resume after Ctrl+C by running the exact same command again.  ``--fresh``
discards the run directory and should only be used intentionally.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_factory_doctor import (
    DEFAULT_CONFIG,
    CompetitionConfig,
    InterruptedTraining,
    StateStore,
    _normalise_probabilities,
    apply_class_bias,
    atomic_save_npy,
    atomic_write_json,
    audit_metadata,
    audit_signals,
    bootstrap_macro_f1_ci,
    build_splits,
    check_time_budget,
    compute_dataset_fingerprint,
    compute_metrics,
    configure_logging,
    dummy_oof_baseline,
    format_seconds,
    load_competition_config,
    load_signals,
    load_tables,
    log_section,
    nested_bias_evaluation,
    parse_seeds,
    prepare_run_dir,
    print_metrics_block,
    resolve_path,
    save_splits,
    set_global_seeds,
    sha256_file,
    sha256_text,
    stratified_subset_indices,
    tune_class_bias,
    utc_now,
    write_submission,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - environment guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

SCRIPT_VERSION = "1.0.0"
LOGGER = logging.getLogger("factory_doctor.cnn")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = REPO_ROOT / "artifacts/factory_doctor/run_cnn"
DEFAULT_SMOKE_DIR = REPO_ROOT / "artifacts/factory_doctor/smoke_cnn"
DEFAULT_STACK_SOURCE = REPO_ROOT / "artifacts/factory_doctor/run_prod_v2"
DEFAULT_SEEDS = "42,2024,7"
FULL_EPOCHS = 40
SMOKE_EPOCHS = 10
FULL_BATCH_SIZE = 128
SMOKE_BATCH_SIZE = 64
FULL_BASE_CHANNELS = 32
SMOKE_BASE_CHANNELS = 16


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
@dataclass
class CNNSettings:
    config_path: Path
    run_dir: Path
    device: str
    smoke: bool
    fresh: bool
    n_splits: int
    seeds: tuple[int, ...]
    epochs: int
    batch_size: int
    learning_rate: float
    min_learning_rate_ratio: float
    weight_decay: float
    dropout: float
    base_channels: int
    inner_holdout: float
    early_stopping_epochs: int
    warmup_epochs: float
    label_smoothing: float
    class_weight_power: float
    grad_clip: float
    amp: bool
    augment: bool
    num_threads: int
    log_every_batches: int
    max_train_rows: int | None
    permutation_epochs: int
    run_permutation: bool
    tune_biases: bool
    recall_floor: float
    refit_full: bool
    stack_source: Path | None
    stack_c: float
    submission_name: str
    allow_sanity_failure: bool
    time_budget_minutes: float | None
    fingerprint: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "script_version": SCRIPT_VERSION,
            "run_dir": str(self.run_dir),
            "device_requested": self.device,
            "smoke": self.smoke,
            "n_splits": self.n_splits,
            "seeds": list(self.seeds),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "min_learning_rate_ratio": self.min_learning_rate_ratio,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "base_channels": self.base_channels,
            "inner_holdout": self.inner_holdout,
            "early_stopping_epochs": self.early_stopping_epochs,
            "warmup_epochs": self.warmup_epochs,
            "label_smoothing": self.label_smoothing,
            "class_weight_power": self.class_weight_power,
            "grad_clip": self.grad_clip,
            "amp": self.amp,
            "augment": self.augment,
            "num_threads": self.num_threads,
            "log_every_batches": self.log_every_batches,
            "max_train_rows": self.max_train_rows,
            "permutation_epochs": self.permutation_epochs,
            "run_permutation": self.run_permutation,
            "tune_biases": self.tune_biases,
            "recall_floor": self.recall_floor,
            "refit_full": self.refit_full,
            "stack_source": str(self.stack_source) if self.stack_source else None,
            "stack_c": self.stack_c,
            "submission_name": self.submission_name,
            "allow_sanity_failure": self.allow_sanity_failure,
            "time_budget_minutes": self.time_budget_minutes,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-safe, resumable Factory Doctor 1D-CNN + CatBoost stacker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Competition YAML")
    parser.add_argument("--run-dir", type=Path, default=None, help="Artifact directory for this run")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "gpu", "cpu"),
        default="auto",
        help="Torch device (auto prefers CUDA)",
    )
    parser.add_argument("--smoke", action="store_true", help="Small end-to-end pipeline validation")
    parser.add_argument("--fresh", action="store_true", help="Delete the run directory before starting")
    parser.add_argument("--n-splits", type=int, default=None, help="Stratified CV folds")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated CNN seeds")
    parser.add_argument("--epochs", type=int, default=None, help="Maximum probe epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--learning-rate", type=float, default=None, help="Peak AdamW learning rate")
    parser.add_argument(
        "--min-lr-ratio", type=float, default=None, help="Final LR as a fraction of peak LR"
    )
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay")
    parser.add_argument("--dropout", type=float, default=None, help="Head dropout")
    parser.add_argument("--base-channels", type=int, default=None, help="Width of the first CNN block")
    parser.add_argument(
        "--inner-holdout",
        type=float,
        default=None,
        help="Fraction of each training fold used only for early stopping",
    )
    parser.add_argument(
        "--early-stopping", type=int, default=None, help="Early-stopping patience in epochs"
    )
    parser.add_argument("--warmup-epochs", type=float, default=None, help="Linear LR warmup epochs")
    parser.add_argument("--label-smoothing", type=float, default=None, help="Cross-entropy smoothing")
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=None,
        help="Per-class weight exponent (0=none, 0.5=mild, 1=fully balanced)",
    )
    parser.add_argument("--grad-clip", type=float, default=None, help="Gradient norm clip")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--no-augment", action="store_true", help="Disable train-time augmentation")
    parser.add_argument("--num-threads", type=int, default=None, help="CPU threads")
    parser.add_argument(
        "--log-every", type=int, default=None, help="Print a progress line every N mini-batches"
    )
    parser.add_argument(
        "--max-train-rows", type=int, default=None, help="Stratified smoke/debug subset of training rows"
    )
    parser.add_argument(
        "--permutation-epochs", type=int, default=None, help="Epochs for the shuffled-target gate"
    )
    parser.add_argument("--skip-permutation", action="store_true", help="Skip the shuffled-label gate")
    parser.add_argument("--no-bias-tuning", action="store_true", help="Disable OOF class-bias tuning")
    parser.add_argument(
        "--recall-floor",
        type=float,
        default=None,
        help="Optional minimum per-class recall targeted during bias tuning",
    )
    parser.add_argument(
        "--no-refit-full",
        action="store_true",
        help="Use the inner-holdout probe model instead of refitting each fold on 100%% of its rows",
    )
    parser.add_argument(
        "--stack-source",
        type=Path,
        default=DEFAULT_STACK_SOURCE,
        help="Existing CatBoost run directory with oof_predictions.parquet and test_predictions.parquet",
    )
    parser.add_argument("--no-stack", action="store_true", help="Evaluate the CNN alone")
    parser.add_argument("--stack-c", type=float, default=None, help="Logistic-stack inverse regularisation")
    parser.add_argument("--submission-name", type=str, default=None, help="Submission CSV filename")
    parser.add_argument(
        "--allow-sanity-failure",
        action="store_true",
        help="Do not abort when the shuffled-label gate fails (not recommended)",
    )
    parser.add_argument(
        "--time-budget-minutes",
        type=float,
        default=None,
        help="Stop cleanly between epochs after this many minutes (resume later)",
    )
    return parser


def build_settings(args: argparse.Namespace, competition: CompetitionConfig) -> CNNSettings:
    smoke = bool(args.smoke)
    n_splits = args.n_splits if args.n_splits is not None else (2 if smoke else competition.n_splits)
    seeds = parse_seeds(args.seeds) if args.seeds else parse_seeds("42" if smoke else DEFAULT_SEEDS)
    epochs = args.epochs if args.epochs is not None else (SMOKE_EPOCHS if smoke else FULL_EPOCHS)
    batch_size = (
        args.batch_size if args.batch_size is not None else (SMOKE_BATCH_SIZE if smoke else FULL_BATCH_SIZE)
    )
    learning_rate = args.learning_rate if args.learning_rate is not None else 3e-3
    min_lr_ratio = args.min_lr_ratio if args.min_lr_ratio is not None else 0.05
    weight_decay = args.weight_decay if args.weight_decay is not None else 1e-4
    dropout = args.dropout if args.dropout is not None else 0.2
    base_channels = (
        args.base_channels
        if args.base_channels is not None
        else (SMOKE_BASE_CHANNELS if smoke else FULL_BASE_CHANNELS)
    )
    inner_holdout = args.inner_holdout if args.inner_holdout is not None else (0.15 if smoke else 0.10)
    early_stopping = args.early_stopping if args.early_stopping is not None else (3 if smoke else 8)
    warmup_epochs = args.warmup_epochs if args.warmup_epochs is not None else (1.0 if smoke else 2.0)
    label_smoothing = args.label_smoothing if args.label_smoothing is not None else 0.0
    class_weight_power = args.class_weight_power if args.class_weight_power is not None else 0.0
    grad_clip = args.grad_clip if args.grad_clip is not None else 5.0
    num_threads = (
        args.num_threads if args.num_threads is not None else min(8, os.cpu_count() or 8)
    )
    log_every = args.log_every if args.log_every is not None else (10 if smoke else 50)
    max_train_rows = args.max_train_rows if args.max_train_rows is not None else (1200 if smoke else None)
    permutation_epochs = (
        args.permutation_epochs if args.permutation_epochs is not None else (2 if smoke else 12)
    )
    recall_floor = args.recall_floor if args.recall_floor is not None else 0.0
    stack_c = args.stack_c if args.stack_c is not None else 1.0

    if args.run_dir is not None:
        run_dir = resolve_path(str(args.run_dir))
    else:
        run_dir = (DEFAULT_SMOKE_DIR if smoke else DEFAULT_RUN_DIR).resolve()
    submission_name = args.submission_name or ("smoke_submission.csv" if smoke else "submission.csv")
    stack_source = None if args.no_stack else resolve_path(str(args.stack_source))

    settings = CNNSettings(
        config_path=resolve_path(str(args.config)),
        run_dir=run_dir,
        device=args.device,
        smoke=smoke,
        fresh=bool(args.fresh),
        n_splits=int(n_splits),
        seeds=seeds,
        epochs=int(epochs),
        batch_size=int(batch_size),
        learning_rate=float(learning_rate),
        min_learning_rate_ratio=float(min_lr_ratio),
        weight_decay=float(weight_decay),
        dropout=float(dropout),
        base_channels=int(base_channels),
        inner_holdout=float(inner_holdout),
        early_stopping_epochs=int(early_stopping),
        warmup_epochs=float(warmup_epochs),
        label_smoothing=float(label_smoothing),
        class_weight_power=float(class_weight_power),
        grad_clip=float(grad_clip),
        amp=not bool(args.no_amp),
        augment=not bool(args.no_augment),
        num_threads=int(num_threads),
        log_every_batches=int(log_every),
        max_train_rows=max_train_rows,
        permutation_epochs=int(permutation_epochs),
        run_permutation=not bool(args.skip_permutation),
        tune_biases=not bool(args.no_bias_tuning),
        recall_floor=float(recall_floor),
        refit_full=not bool(args.no_refit_full),
        stack_source=stack_source,
        stack_c=float(stack_c),
        submission_name=submission_name,
        allow_sanity_failure=bool(args.allow_sanity_failure),
        time_budget_minutes=args.time_budget_minutes,
    )
    validate_settings(settings, competition)
    settings.fingerprint = compute_cnn_fingerprint(settings, competition)
    return settings


def validate_settings(settings: CNNSettings, competition: CompetitionConfig) -> None:
    if torch is None:
        raise RuntimeError(
            "torch is not installed in this environment. Install a CUDA build matching the GPU, e.g. "
            "python -m pip install torch --index-url https://download.pytorch.org/whl/cu130"
        )
    if not 2 <= settings.n_splits <= 10:
        raise ValueError("--n-splits must be between 2 and 10")
    if settings.epochs < 1:
        raise ValueError("--epochs must be positive")
    if settings.batch_size < 8:
        raise ValueError("--batch-size must be at least 8")
    if not 0.00005 <= settings.learning_rate <= 0.1:
        raise ValueError("--learning-rate must be in [0.00005, 0.1]")
    if not 0.0 <= settings.min_learning_rate_ratio <= 1.0:
        raise ValueError("--min-lr-ratio must be in [0, 1]")
    if settings.weight_decay < 0:
        raise ValueError("--weight-decay must be non-negative")
    if not 0.0 <= settings.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if settings.base_channels < 4:
        raise ValueError("--base-channels must be at least 4")
    if not 0.02 <= settings.inner_holdout <= 0.4:
        raise ValueError("--inner-holdout must be in [0.02, 0.4]")
    if settings.early_stopping_epochs < 1:
        raise ValueError("--early-stopping must be positive")
    if not 0.0 <= settings.warmup_epochs <= settings.epochs:
        raise ValueError("--warmup-epochs must be in [0, --epochs]")
    if not 0.0 <= settings.label_smoothing < 1.0:
        raise ValueError("--label-smoothing must be in [0, 1)")
    if not 0.0 <= settings.class_weight_power <= 1.0:
        raise ValueError("--class-weight-power must be in [0, 1]")
    if settings.grad_clip <= 0:
        raise ValueError("--grad-clip must be positive")
    if settings.log_every_batches < 1:
        raise ValueError("--log-every must be positive")
    if not 0.0 <= settings.recall_floor <= 1.0:
        raise ValueError("--recall-floor must be in [0, 1]")
    if settings.permutation_epochs < 1:
        raise ValueError("--permutation-epochs must be positive")
    if settings.stack_c <= 0:
        raise ValueError("--stack-c must be positive")
    if settings.max_train_rows is not None and settings.max_train_rows < settings.n_splits * len(
        competition.class_labels
    ):
        raise ValueError("--max-train-rows is too small for stratified folds")


def compute_cnn_fingerprint(settings: CNNSettings, competition: CompetitionConfig) -> str:
    """Only training-relevant settings are fingerprinted.

    Stacking, bias tuning and submission options deliberately excluded so those
    can be re-run against completed CNN checkpoints without retraining.
    """
    payload = {
        "state_version": 1,
        "script_version": SCRIPT_VERSION,
        "competition_config_sha": sha256_file(competition.path),
        "split_seed": competition.seed,
        "n_splits": settings.n_splits,
        "seeds": list(settings.seeds),
        "epochs": settings.epochs,
        "batch_size": settings.batch_size,
        "learning_rate": settings.learning_rate,
        "min_learning_rate_ratio": settings.min_learning_rate_ratio,
        "weight_decay": settings.weight_decay,
        "dropout": settings.dropout,
        "base_channels": settings.base_channels,
        "inner_holdout": settings.inner_holdout,
        "early_stopping_epochs": settings.early_stopping_epochs,
        "warmup_epochs": settings.warmup_epochs,
        "label_smoothing": settings.label_smoothing,
        "class_weight_power": settings.class_weight_power,
        "grad_clip": settings.grad_clip,
        "amp": settings.amp,
        "augment": settings.augment,
        "max_train_rows": settings.max_train_rows,
        "permutation_epochs": settings.permutation_epochs,
        "refit_full": settings.refit_full,
        "smoke": settings.smoke,
    }
    return sha256_text(json.dumps(payload, sort_keys=True))


# ---------------------------------------------------------------------------
# Device, model and data channels
# ---------------------------------------------------------------------------
def resolve_torch_device(requested: str, state: StateStore):
    if torch is None:
        raise RuntimeError("torch is not available")
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested in {"cuda", "gpu"}:
            raise RuntimeError("--device cuda/gpu was requested, but torch reports no CUDA GPU")
        LOGGER.warning("No CUDA GPU detected; falling back to CPU")
        return torch.device("cpu")
    if requested == "auto" and state.data.get("force_cpu"):
        LOGGER.warning("Previous run recorded a CUDA failure; continuing on CPU (state.force_cpu=true)")
        return torch.device("cpu")
    properties = torch.cuda.get_device_properties(0)
    LOGGER.info(
        "CUDA device 0: %s | capability=%d.%d | SMs=%d | memory=%.2f GB",
        torch.cuda.get_device_name(0),
        properties.major,
        properties.minor,
        properties.multi_processor_count,
        properties.total_memory / (1024.0**3),
    )
    return torch.device("cuda")


def setup_torch(settings: CNNSettings, device) -> bool:
    if torch is None:
        raise RuntimeError("torch is not available")
    torch.set_num_threads(max(1, int(settings.num_threads)))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    amp = bool(settings.amp and device.type == "cuda")
    if settings.amp and not amp:
        LOGGER.warning("AMP requested but the device is CPU; running in float32")
    return amp


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def build_input_channels(raw: np.ndarray, name: str) -> np.ndarray:
    """Per-row z-scored raw signal + per-row z-scored first difference.

    The transform uses only the row itself, so no fold or test statistic is
    ever estimated.  This is both leakage-safe and robust to sensor gain.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError(f"{name} signals must be 2D, got {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError(f"{name} signals contain non-finite values")
    mean = raw.mean(axis=1, keepdims=True)
    std = raw.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    channel0 = (raw - mean) / std
    difference = np.empty_like(raw)
    difference[:, 0] = 0.0
    np.subtract(raw[:, 1:], raw[:, :-1], out=difference[:, 1:])
    diff_std = difference.std(axis=1, keepdims=True)
    diff_std = np.where(diff_std < 1e-8, 1.0, diff_std).astype(np.float32)
    channel1 = difference / diff_std
    channels = np.stack([channel0, channel1], axis=1).astype(np.float32, copy=False)
    np.clip(channels, -10.0, 10.0, out=channels)
    if not np.isfinite(channels).all():
        raise RuntimeError(f"{name} input channels contain non-finite values")
    LOGGER.info("%s input channels: shape=%s dtype=%s", name, channels.shape, channels.dtype)
    return np.ascontiguousarray(channels)


if torch is not None:

    class ConvNormAct(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
            super().__init__()
            padding = kernel_size // 2
            self.net = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.SiLU(inplace=True),
            )

        def forward(self, x):  # type: ignore[override]
            return self.net(x)

    class SignalCNN(nn.Module):
        """Compact 1D CNN with global average+max pooling."""

        def __init__(
            self,
            in_channels: int,
            class_count: int,
            base_channels: int = 32,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            c = int(base_channels)
            self.stem = ConvNormAct(in_channels, c, kernel_size=9)
            self.stem_pool = nn.MaxPool1d(2)
            self.block1 = nn.Sequential(
                ConvNormAct(c, c, kernel_size=7),
                nn.MaxPool1d(2),
            )
            self.block2 = nn.Sequential(
                ConvNormAct(c, 2 * c, kernel_size=5),
                ConvNormAct(2 * c, 2 * c, kernel_size=5),
                nn.MaxPool1d(2),
            )
            self.block3 = nn.Sequential(
                ConvNormAct(2 * c, 4 * c, kernel_size=3),
                ConvNormAct(4 * c, 4 * c, kernel_size=3),
                nn.MaxPool1d(2),
            )
            self.block4 = nn.Sequential(
                ConvNormAct(4 * c, 8 * c, kernel_size=3),
                nn.MaxPool1d(2),
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(16 * c, 256),
                nn.SiLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(256, class_count),
            )

        def forward(self, x):  # type: ignore[override]
            x = self.stem_pool(self.stem(x))
            x = self.block1(x)
            x = self.block2(x)
            x = self.block3(x)
            x = self.block4(x)
            pooled = torch.cat(
                [
                    F.adaptive_avg_pool1d(x, 1).flatten(1),
                    F.adaptive_max_pool1d(x, 1).flatten(1),
                ],
                dim=1,
            )
            return self.head(pooled)


def make_torch_tensor(channels: np.ndarray):
    if torch is None:
        raise RuntimeError("torch is not available")
    return torch.from_numpy(np.ascontiguousarray(channels, dtype=np.float32))


def inner_split_indices(
    y_train: np.ndarray,
    inner_holdout: float,
    seed: int,
    fold_index: int,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(len(y_train), dtype=np.int64)
    holdout_rows = int(round(len(rows) * float(inner_holdout)))
    if holdout_rows < class_count * 2:
        raise ValueError(
            f"Inner holdout has only {holdout_rows} rows; increase --inner-holdout or training rows"
        )
    train_rows, val_rows = train_test_split(
        rows,
        test_size=float(inner_holdout),
        stratify=y_train,
        random_state=int(seed + 1009 * fold_index),
        shuffle=True,
    )
    train_rows = np.sort(train_rows.astype(np.int64))
    val_rows = np.sort(val_rows.astype(np.int64))
    if np.intersect1d(train_rows, val_rows).size:
        raise RuntimeError("Inner split overlaps")
    counts = np.bincount(y_train[val_rows], minlength=class_count)
    if (counts == 0).any():
        raise RuntimeError(f"Inner holdout is missing a class: {counts.tolist()}")
    return train_rows, val_rows


def class_weight_array(
    y_train: np.ndarray, class_count: int, power: float
) -> np.ndarray | None:
    if power <= 0:
        return None
    counts = np.bincount(y_train, minlength=class_count).astype(np.float64)
    if (counts == 0).any():
        raise RuntimeError("Cannot balance classes when a class has zero training rows")
    weights = (len(y_train) / (class_count * counts)) ** float(power)
    weights /= weights.mean()
    return weights


def lr_at_epoch(
    epoch: int,
    total_epochs: int,
    peak_lr: float,
    warmup_epochs: float,
    min_lr_ratio: float,
) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return float(peak_lr * (epoch + 1.0) / warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1e-9, total_epochs - warmup_epochs)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine))


# ---------------------------------------------------------------------------
# Checkpointing and the PyTorch training loop
# ---------------------------------------------------------------------------
def save_torch_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically save a checkpoint, tolerating transient Windows file locks.

    Antivirus/search indexing can briefly hold either the temporary file or the
    destination after ``torch.save``.  A single immediate ``os.replace`` then
    raises WinError 5 even though nothing is wrong with training.  Unique
    temporary names avoid stale-lock collisions, and bounded retries preserve
    atomic replacement instead of risking a directly overwritten checkpoint.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    torch.save(payload, temporary)
    last_error: PermissionError | None = None
    for attempt in range(30):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            last_error = error
            if attempt in (0, 4, 14, 29):
                LOGGER.warning(
                    "Checkpoint replace locked (%s); retry %d/30 for %s",
                    error,
                    attempt + 1,
                    path,
                )
            time.sleep(0.20)
    raise RuntimeError(
        f"Could not replace checkpoint {path} after 30 retries. "
        f"The completed new checkpoint is preserved at {temporary}. "
        "Close any process scanning/opening it and rerun the same command to resume."
    ) from last_error


def load_torch_checkpoint(path: Path, map_location: Any = "cpu") -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location=map_location)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(payload: dict[str, Any]) -> None:
    if "torch_rng_state" in payload:
        state = payload["torch_rng_state"]
        # Checkpoints loaded with map_location="cuda" move every saved tensor,
        # including this CPU byte tensor, to the GPU.  set_rng_state requires a
        # CPU ByteTensor, so always move/cast it back before restoring.
        if torch.is_tensor(state):
            state = state.to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(state)
    if "numpy_rng_state" in payload:
        np.random.set_state(payload["numpy_rng_state"])
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    cuda_states = payload.get("cuda_rng_state_all")
    if cuda_states and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(
                [
                    state.to(device="cpu", dtype=torch.uint8) if torch.is_tensor(state) else state
                    for state in cuda_states
                ]
            )
        except Exception as error:  # pragma: no cover - device changes
            LOGGER.warning("Could not restore CUDA RNG state: %s", error)


def _autocast(amp: bool):
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp)


def _make_scaler(amp: bool):
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.amp.GradScaler(device_type, enabled=amp)


def _augment_batch(xb):
    if torch.rand(()) < 0.5:
        shift = int(torch.randint(-128, 129, (1,)).item())
        if shift:
            xb = torch.roll(xb, shifts=shift, dims=2)
    if torch.rand(()) < 0.5:
        xb = xb + 0.02 * torch.randn_like(xb)
    return xb


def run_epoch(
    *,
    model,
    x_cpu,
    y_cpu,
    criterion,
    optimizer,
    scaler,
    device,
    batch_size: int,
    amp: bool,
    augment: bool,
    grad_clip: float,
    log_every: int,
    log_label: str,
    epoch: int,
    total_epochs: int,
    lr: float,
    stage_started: float,
) -> dict[str, float]:
    model.train()
    row_count = int(len(x_cpu))
    # BatchNorm1d needs more than one row when training.  Drop at most one row
    # from the shuffled epoch if the remainder would be a singleton.
    effective_rows = row_count - 1 if row_count > 1 and row_count % batch_size == 1 else row_count
    steps = int(math.ceil(effective_rows / batch_size))
    order = torch.randperm(row_count)[:effective_rows]
    total_loss = 0.0
    total_correct = 0
    total_rows = 0
    epoch_started = time.perf_counter()
    for step, start in enumerate(range(0, effective_rows, batch_size), start=1):
        rows = order[start : start + batch_size]
        xb = x_cpu[rows].to(device, non_blocking=True)
        yb = y_cpu[rows].to(device, non_blocking=True)
        if augment:
            xb = _augment_batch(xb)
        optimizer.zero_grad(set_to_none=True)
        if amp:
            with _autocast(True):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        batch_rows = int(len(rows))
        total_loss += float(loss.detach().item()) * batch_rows
        total_correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
        total_rows += batch_rows
        if step % log_every == 0 or step == steps:
            elapsed = time.perf_counter() - stage_started
            LOGGER.info(
                "PROGRESS %s epoch %d/%d batch %d/%d | loss=%.5f | acc=%.5f | lr=%.6f | "
                "%.1f rows/s | elapsed=%s",
                log_label,
                epoch + 1,
                total_epochs,
                step,
                steps,
                total_loss / max(1, total_rows),
                total_correct / max(1, total_rows),
                lr,
                total_rows / max(1e-9, time.perf_counter() - epoch_started),
                format_seconds(elapsed),
            )
    return {
        "loss": total_loss / max(1, total_rows),
        "accuracy": total_correct / max(1, total_rows),
        "epoch_seconds": time.perf_counter() - epoch_started,
    }


@torch.no_grad()
def evaluate_network(
    *,
    model,
    x_cpu,
    y_cpu,
    criterion,
    device,
    batch_size: int,
    amp: bool,
) -> dict[str, Any]:
    model.eval()
    row_count = int(len(x_cpu))
    total_loss = 0.0
    total_correct = 0
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for start in range(0, row_count, batch_size):
        xb = x_cpu[start : start + batch_size].to(device, non_blocking=True)
        yb = y_cpu[start : start + batch_size].to(device, non_blocking=True)
        with _autocast(amp):
            logits = model(xb)
            loss = criterion(logits, yb)
        batch_rows = int(len(xb))
        total_loss += float(loss.detach().item()) * batch_rows
        total_correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
        predictions.append(logits.detach().argmax(dim=1).cpu().numpy())
        probabilities.append(F.softmax(logits.detach().float(), dim=1).cpu().numpy())
    prediction_array = np.concatenate(predictions).astype(np.int64)
    probability_array = _normalise_probabilities(np.concatenate(probabilities))
    labels = np.arange(int(max(probability_array.shape[1], prediction_array.max() + 1)))
    return {
        "loss": total_loss / max(1, row_count),
        "accuracy": total_correct / max(1, row_count),
        "macro_f1": float(
            f1_score(y_cpu.numpy(), prediction_array, labels=labels, average="macro", zero_division=0)
        ),
        "probabilities": probability_array,
    }


@torch.no_grad()
def predict_network(
    *,
    model,
    x_cpu,
    device,
    batch_size: int,
    amp: bool,
) -> np.ndarray:
    model.eval()
    probabilities: list[np.ndarray] = []
    for start in range(0, int(len(x_cpu)), batch_size):
        xb = x_cpu[start : start + batch_size].to(device, non_blocking=True)
        with _autocast(amp):
            logits = model(xb)
        probabilities.append(F.softmax(logits.detach().float(), dim=1).cpu().numpy())
    return _normalise_probabilities(np.concatenate(probabilities))


def train_network(
    *,
    model,
    x_train,
    y_train,
    x_eval,
    y_eval,
    criterion,
    optimizer,
    scaler,
    device,
    settings: CNNSettings,
    amp: bool,
    stage: str,
    fold: int,
    seed: int,
    fingerprint: str,
    schedule_epochs: int,
    stop_epoch: int,
    patience: int,
    track_best: bool,
    last_path: Path,
    best_path: Path,
    budget_check,
) -> dict[str, Any]:
    """Train/resume one stage and return the best inner-holdout information."""
    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_epoch = 0
    start_epoch = 0
    log_label = f"[fold {fold}][seed {seed}][{stage}]"
    train_rows = int(len(x_train))
    eval_rows = int(len(x_eval)) if x_eval is not None else 0

    if last_path.exists():
        checkpoint = load_torch_checkpoint(last_path)
        if checkpoint.get("fingerprint") != fingerprint:
            raise RuntimeError(
                f"Checkpoint {last_path} belongs to a different configuration. Use --fresh or a new --run-dir."
            )
        for key, expected in (
            ("stage", stage),
            ("fold", fold),
            ("seed", seed),
            ("schedule_epochs", schedule_epochs),
            ("stop_epoch", stop_epoch),
            ("train_rows", train_rows),
            ("eval_rows", eval_rows),
        ):
            if checkpoint.get(key) != expected:
                raise RuntimeError(
                    f"Checkpoint {last_path} has {key}={checkpoint.get(key)!r}, expected {expected!r}. "
                    "Use --fresh or a new --run-dir."
                )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scaler is not None and checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        restore_rng_state(checkpoint)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_score", float("-inf")))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        history = list(checkpoint.get("history", []))
        if checkpoint.get("finished") or start_epoch > stop_epoch:
            if track_best:
                LOGGER.info(
                    "%s already complete (last epoch %d/%d, best epoch %d)",
                    log_label,
                    int(checkpoint["epoch"]) + 1,
                    stop_epoch + 1,
                    best_epoch + 1,
                )
            else:
                LOGGER.info(
                    "%s already complete (last epoch %d/%d)",
                    log_label,
                    int(checkpoint["epoch"]) + 1,
                    stop_epoch + 1,
                )
            return {
                "history": history,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "last_epoch": int(checkpoint["epoch"]),
                "finished": True,
                "resumed": True,
            }
        if track_best:
            LOGGER.info(
                "%s RESUME from epoch %d/%d | best epoch %d | best macro_f1=%.5f",
                log_label,
                start_epoch + 1,
                stop_epoch + 1,
                best_epoch + 1,
                best_score,
            )
        else:
            LOGGER.info(
                "%s RESUME from epoch %d/%d",
                log_label,
                start_epoch + 1,
                stop_epoch + 1,
            )
    else:
        LOGGER.info(
            "%s START | train=%d eval=%d | schedule=%d stop_epoch=%d | patience=%d",
            log_label,
            train_rows,
            eval_rows,
            schedule_epochs,
            stop_epoch + 1,
            patience if track_best else 0,
        )

    epoch = start_epoch
    while epoch <= stop_epoch:
        budget_check()
        lr = lr_at_epoch(
            epoch,
            schedule_epochs,
            settings.learning_rate,
            settings.warmup_epochs,
            settings.min_learning_rate_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        stage_started = time.perf_counter()
        train_metrics = run_epoch(
            model=model,
            x_cpu=x_train,
            y_cpu=y_train,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            batch_size=settings.batch_size,
            amp=amp,
            augment=settings.augment,
            grad_clip=settings.grad_clip,
            log_every=settings.log_every_batches,
            log_label=log_label,
            epoch=epoch,
            total_epochs=stop_epoch + 1,
            lr=lr,
            stage_started=stage_started,
        )
        eval_metrics = None
        if x_eval is not None and y_eval is not None:
            eval_metrics = evaluate_network(
                model=model,
                x_cpu=x_eval,
                y_cpu=y_eval,
                criterion=criterion,
                device=device,
                batch_size=settings.batch_size,
                amp=amp,
            )
        improved = False
        if track_best and eval_metrics is not None:
            score = float(eval_metrics["macro_f1"])
            if score > best_score + 1e-9:
                best_score = score
                best_epoch = epoch
                improved = True
                save_torch_checkpoint(
                    best_path,
                    {
                        "fingerprint": fingerprint,
                        "stage": stage,
                        "fold": fold,
                        "seed": seed,
                        "epoch": epoch,
                        "score": best_score,
                        "model_state": model.state_dict(),
                        "train_rows": train_rows,
                        "eval_rows": eval_rows,
                        "created_at": utc_now(),
                    },
                )
        finished = epoch >= stop_epoch
        if (
            track_best
            and eval_metrics is not None
            and patience > 0
            and (epoch - best_epoch) >= patience
        ):
            finished = True
            LOGGER.info(
                "%s EARLY STOP at epoch %d | best epoch %d | best inner macro_f1=%.5f",
                log_label,
                epoch + 1,
                best_epoch + 1,
                best_score,
            )
        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "inner_loss": eval_metrics["loss"] if eval_metrics else None,
                "inner_macro_f1": eval_metrics["macro_f1"] if eval_metrics else None,
                "inner_accuracy": eval_metrics["accuracy"] if eval_metrics else None,
                "epoch_seconds": train_metrics["epoch_seconds"],
                "improved": improved,
            }
        )
        payload = {
            "fingerprint": fingerprint,
            "stage": stage,
            "fold": fold,
            "seed": seed,
            "schedule_epochs": schedule_epochs,
            "stop_epoch": stop_epoch,
            "train_rows": train_rows,
            "eval_rows": eval_rows,
            "epoch": epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "finished": finished,
            "history": history,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            **capture_rng_state(),
        }
        save_torch_checkpoint(last_path, payload)
        recent = history[-10:]
        average_epoch = float(np.mean([entry["epoch_seconds"] for entry in recent]))
        elapsed = float(sum(entry["epoch_seconds"] for entry in history))
        remaining = max(0, stop_epoch - epoch)
        eval_text = ""
        if eval_metrics is not None:
            eval_text = (
                f" | inner_loss={eval_metrics['loss']:.5f}"
                f" | inner_macroF1={eval_metrics['macro_f1']:.5f}"
                f" | best={best_score:.5f}@{best_epoch + 1}"
            )
        LOGGER.info(
            "EPOCH %s %d/%d | train_loss=%.5f | train_acc=%.5f%s | lr=%.6f | epoch_time=%s | "
            "elapsed=%s | eta=%s",
            log_label,
            epoch + 1,
            stop_epoch + 1,
            train_metrics["loss"],
            train_metrics["accuracy"],
            eval_text,
            lr,
            format_seconds(train_metrics["epoch_seconds"]),
            format_seconds(elapsed),
            format_seconds(average_epoch * remaining) if remaining else "0s",
        )
        if finished:
            break
        epoch += 1

    return {
        "history": history,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "last_epoch": int(history[-1]["epoch"]) if history else start_epoch,
        "finished": True,
        "resumed": start_epoch > 0,
    }


# ---------------------------------------------------------------------------
# Per-fold training orchestration
# ---------------------------------------------------------------------------
@dataclass
class CNNTrainContext:
    settings: CNNSettings
    competition: CompetitionConfig
    y: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]
    assignment: np.ndarray
    train_meta: pd.DataFrame
    test_meta: pd.DataFrame
    train_source_indices: np.ndarray
    dataset_fingerprint: str
    train_channels: Any
    test_channels: Any
    state: StateStore
    device: Any
    amp: bool
    actual_device: str
    started_at: float


def fold_seed_paths(run_dir: Path, fold: int, seed: int) -> dict[str, Path]:
    stem = f"cnn_f{fold}_s{seed}"
    return {
        "probe_last": run_dir / "models" / f"{stem}_probe_last.pt",
        "probe_best": run_dir / "models" / f"{stem}_probe_best.pt",
        "final_last": run_dir / "models" / f"{stem}_final_last.pt",
        "history": run_dir / "models" / f"{stem}_history.json",
        "meta": run_dir / "models" / f"{stem}_meta.json",
        "val_probs": run_dir / "predictions" / f"{stem}_val_probs.npy",
        "test_probs": run_dir / "predictions" / f"{stem}_test_probs.npy",
    }


def permutation_paths(run_dir: Path) -> dict[str, Path]:
    return {
        "last": run_dir / "models" / "permutation_fold0_last.pt",
        "history": run_dir / "models" / "permutation_fold0_history.json",
        "meta": run_dir / "models" / "permutation_fold0_meta.json",
    }


def majority_macro_f1(y_train: np.ndarray, y_eval: np.ndarray, class_count: int) -> float:
    majority = int(np.bincount(y_train, minlength=class_count).argmax())
    predictions = np.full(len(y_eval), majority, dtype=np.int64)
    return float(
        f1_score(
            y_eval,
            predictions,
            labels=np.arange(class_count),
            average="macro",
            zero_division=0,
        )
    )


def run_permutation_gate(context: CNNTrainContext) -> dict[str, Any]:
    settings = context.settings
    competition = context.competition
    cached = context.state.data.get("sanity", {}).get("permutation")
    if cached:
        if cached.get("skipped"):
            if not settings.run_permutation:
                LOGGER.warning(
                    "Shuffled-target gate was skipped by --skip-permutation in this run; "
                    "continuing without it."
                )
                return cached
            LOGGER.warning(
                "Shuffled-target gate was previously skipped; running it now that it is enabled."
            )
        else:
            LOGGER.info(
                "Permutation sanity check already recorded: macro_f1=%.5f threshold=%.5f pass=%s",
                cached.get("macro_f1", float("nan")),
                cached.get("threshold", float("nan")),
                cached.get("passed"),
            )
            if not cached.get("passed") and not settings.allow_sanity_failure:
                raise RuntimeError(
                    "A previous shuffled-target gate failed. Re-run with --allow-sanity-failure "
                    "only after investigating the audit files."
                )
            return cached
    if not settings.run_permutation:
        result = {"skipped": True, "checked_at": utc_now()}
        context.state.data.setdefault("sanity", {})["permutation"] = result
        context.state.save()
        LOGGER.warning("Shuffled-target gate skipped by --skip-permutation")
        return result

    train_index, val_index = context.folds[0]
    class_count = len(competition.class_labels)
    rng = np.random.default_rng(competition.seed + 991)
    shuffled_y = rng.permutation(context.y[train_index])
    true_val_y = context.y[val_index]
    x_train = context.train_channels[torch.from_numpy(train_index)]
    x_val = context.train_channels[torch.from_numpy(val_index)]
    y_train = torch.from_numpy(np.ascontiguousarray(shuffled_y, dtype=np.int64))
    y_val = torch.from_numpy(np.ascontiguousarray(true_val_y, dtype=np.int64))
    dummy = majority_macro_f1(shuffled_y, true_val_y, class_count)
    permutation_epochs = int(settings.permutation_epochs)
    seed = competition.seed + 991
    LOGGER.info(
        "SHUFFLED-TARGET GATE | train=%d eval=%d | %d epochs | expected ~chance (%.3f)",
        len(x_train),
        len(x_val),
        permutation_epochs,
        dummy,
    )

    set_torch_seed(seed)
    model = SignalCNN(
        in_channels=2,
        class_count=class_count,
        base_channels=settings.base_channels,
        dropout=settings.dropout,
    ).to(context.device)
    weights = class_weight_array(shuffled_y, class_count, settings.class_weight_power)
    criterion = nn.CrossEntropyLoss(
        weight=(
            torch.tensor(weights, dtype=torch.float32, device=context.device)
            if weights is not None
            else None
        ),
        label_smoothing=settings.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    scaler = _make_scaler(context.amp)
    paths = permutation_paths(settings.run_dir)
    started = time.perf_counter()
    try:
        result = train_network(
            model=model,
            x_train=x_train,
            y_train=y_train,
            x_eval=x_val,
            y_eval=y_val,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=context.device,
            settings=settings,
            amp=context.amp,
            stage="permutation",
            fold=0,
            seed=seed,
            fingerprint=settings.fingerprint,
            schedule_epochs=permutation_epochs,
            stop_epoch=permutation_epochs - 1,
            patience=0,
            track_best=False,
            last_path=paths["last"],
            best_path=paths["last"],
            budget_check=lambda: check_time_budget(context, "permutation gate"),
        )
    except InterruptedTraining:
        raise
    checkpoint = load_torch_checkpoint(paths["last"])
    model.load_state_dict(checkpoint["model_state"])
    probabilities = predict_network(
        model=model,
        x_cpu=x_val,
        device=context.device,
        batch_size=settings.batch_size,
        amp=context.amp,
    )
    predictions = probabilities.argmax(axis=1)
    score = float(
        f1_score(
            true_val_y,
            predictions,
            labels=np.arange(class_count),
            average="macro",
            zero_division=0,
        )
    )
    threshold = max(0.45 if settings.smoke else 0.35, dummy + (0.15 if settings.smoke else 0.10))
    passed = bool(score <= threshold)
    elapsed = time.perf_counter() - started
    payload = {
        "macro_f1": score,
        "dummy_macro_f1": dummy,
        "threshold": threshold,
        "passed": passed,
        "epochs": permutation_epochs,
        "train_rows": int(len(x_train)),
        "eval_rows": int(len(x_val)),
        "elapsed_seconds": round(elapsed, 2),
        "checked_at": utc_now(),
        "overridden": bool(not passed and settings.allow_sanity_failure),
        "prediction_distribution": {
            str(label): int((predictions == index).sum())
            for index, label in enumerate(competition.class_labels)
        },
    }
    atomic_write_json(paths["history"], result["history"])
    atomic_write_json(paths["meta"], payload)
    context.state.data.setdefault("sanity", {})["permutation"] = payload
    context.state.save()
    if passed:
        LOGGER.info(
            "PERMUTATION PASS | shuffled-target macro_f1=%.5f <= threshold=%.5f (dummy=%.5f) in %s",
            score,
            threshold,
            dummy,
            format_seconds(elapsed),
        )
    else:
        message = (
            f"Permutation check FAILED: shuffled-target macro-F1={score:.5f} exceeds "
            f"threshold={threshold:.5f}. The model may be exploiting leakage or duplicate rows."
        )
        if settings.allow_sanity_failure:
            LOGGER.error("%s Continuing only because --allow-sanity-failure was supplied.", message)
        else:
            raise RuntimeError(message)
    return payload


def _checkpoint_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    checkpoint = load_torch_checkpoint(path)
    return list(checkpoint.get("history", []))


def train_fold_seed(context: CNNTrainContext, fold_index: int, seed: int) -> None:
    settings = context.settings
    competition = context.competition
    class_count = len(competition.class_labels)
    train_index, val_index = context.folds[fold_index]
    y = context.y
    x_train_full = context.train_channels[torch.from_numpy(train_index)]
    y_train_full = torch.from_numpy(np.ascontiguousarray(y[train_index], dtype=np.int64))
    x_val = context.train_channels[torch.from_numpy(val_index)]
    y_val = torch.from_numpy(np.ascontiguousarray(y[val_index], dtype=np.int64))
    x_test = context.test_channels
    paths = fold_seed_paths(settings.run_dir, fold_index, seed)
    entry = context.state.fold_seed(fold_index, seed)
    if entry.get("status") == "complete" and paths["val_probs"].exists() and paths["test_probs"].exists():
        LOGGER.info(
            "[fold %d][seed %d] already complete; skipping (OOF macro_f1=%.5f)",
            fold_index,
            seed,
            float(entry.get("val_macro_f1", float("nan"))),
        )
        return

    check_time_budget(context, f"fold {fold_index} seed {seed}")
    inner_train_rows, inner_val_rows = inner_split_indices(
        y[train_index],
        settings.inner_holdout,
        seed,
        fold_index,
        class_count,
    )
    inner_train_tensor = torch.from_numpy(inner_train_rows)
    inner_val_tensor = torch.from_numpy(inner_val_rows)
    probe_label = f"[fold {fold_index}][seed {seed}][probe]"
    LOGGER.info(
        "%s rows: fold_train=%d inner_train=%d inner_val=%d outer_val=%d",
        probe_label,
        len(train_index),
        len(inner_train_rows),
        len(inner_val_rows),
        len(val_index),
    )

    entry = context.state.fold_seed(fold_index, seed)
    probe_info = dict(entry.get("probe") or {})
    probe_history: list[dict[str, Any]] = []
    probe_complete = bool(probe_info.get("status") == "complete" and paths["probe_best"].exists())
    if not probe_complete and paths["probe_last"].exists():
        checkpoint = load_torch_checkpoint(paths["probe_last"])
        if checkpoint.get("finished") and paths["probe_best"].exists():
            probe_complete = True
    if probe_complete:
        probe_history = _checkpoint_history(paths["probe_last"])
        best_payload = load_torch_checkpoint(paths["probe_best"])
        best_epoch = int(best_payload["epoch"])
        best_score = float(best_payload["score"])
        LOGGER.info(
            "%s already complete; best epoch=%d inner macro_f1=%.5f",
            probe_label,
            best_epoch + 1,
            best_score,
        )
        if probe_info.get("status") != "complete":
            probe_info = {
                "status": "complete",
                "best_epoch": best_epoch,
                "best_score": best_score,
                "recovered_from_checkpoint": True,
            }
            context.state.update_fold_seed(fold_index, seed, {"probe": probe_info})
    else:
        set_torch_seed(seed + 1009 * fold_index)
        model = SignalCNN(
            in_channels=2,
            class_count=class_count,
            base_channels=settings.base_channels,
            dropout=settings.dropout,
        ).to(context.device)
        weights = class_weight_array(y[train_index][inner_train_rows], class_count, settings.class_weight_power)
        criterion = nn.CrossEntropyLoss(
            weight=(
                torch.tensor(weights, dtype=torch.float32, device=context.device)
                if weights is not None
                else None
            ),
            label_smoothing=settings.label_smoothing,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        scaler = _make_scaler(context.amp)
        probe_result = train_network(
            model=model,
            x_train=x_train_full[inner_train_tensor],
            y_train=y_train_full[inner_train_tensor],
            x_eval=x_train_full[inner_val_tensor],
            y_eval=y_train_full[inner_val_tensor],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=context.device,
            settings=settings,
            amp=context.amp,
            stage="probe",
            fold=fold_index,
            seed=seed,
            fingerprint=settings.fingerprint,
            schedule_epochs=settings.epochs,
            stop_epoch=settings.epochs - 1,
            patience=settings.early_stopping_epochs,
            track_best=True,
            last_path=paths["probe_last"],
            best_path=paths["probe_best"],
            budget_check=lambda: check_time_budget(context, f"fold {fold_index} seed {seed} probe"),
        )
        if not paths["probe_best"].exists():
            raise RuntimeError("Probe training finished without a best checkpoint")
        best_epoch = int(probe_result["best_epoch"])
        best_score = float(probe_result["best_score"])
        probe_info = {
            "status": "complete",
            "best_epoch": best_epoch,
            "best_score": best_score,
            "epochs_run": len(probe_result["history"]),
            "train_rows": int(len(inner_train_rows)),
            "inner_val_rows": int(len(inner_val_rows)),
            "elapsed_seconds": round(
                float(sum(item["epoch_seconds"] for item in probe_result["history"])), 2
            ),
            "completed_at": utc_now(),
        }
        probe_history = probe_result["history"]
        atomic_write_json(paths["history"], probe_result["history"])
        context.state.update_fold_seed(fold_index, seed, {"probe": probe_info})
        LOGGER.info(
            "%s COMPLETE | best epoch=%d | inner macro_f1=%.5f",
            probe_label,
            best_epoch + 1,
            best_score,
        )

    final_info = dict((context.state.fold_seed(fold_index, seed).get("final") or {}))
    final_complete = bool(final_info.get("status") == "complete" and paths["final_last"].exists())
    if not final_complete and paths["final_last"].exists():
        checkpoint = load_torch_checkpoint(paths["final_last"])
        if checkpoint.get("finished"):
            final_complete = True
            if final_info.get("status") != "complete":
                final_info = {
                    "status": "complete",
                    "epochs": int(checkpoint.get("epoch", -1)) + 1,
                    "train_rows": int(checkpoint.get("train_rows", len(train_index))),
                    "recovered_from_checkpoint": True,
                    "completed_at": utc_now(),
                }
                context.state.update_fold_seed(fold_index, seed, {"final": final_info})
    if settings.refit_full:
        if not final_complete:
            final_epochs = best_epoch + 1
            set_torch_seed(seed + 50021 + 1009 * fold_index)
            model = SignalCNN(
                in_channels=2,
                class_count=class_count,
                base_channels=settings.base_channels,
                dropout=settings.dropout,
            ).to(context.device)
            weights = class_weight_array(y[train_index], class_count, settings.class_weight_power)
            criterion = nn.CrossEntropyLoss(
                weight=(
                    torch.tensor(weights, dtype=torch.float32, device=context.device)
                    if weights is not None
                    else None
                ),
                label_smoothing=settings.label_smoothing,
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
            )
            scaler = _make_scaler(context.amp)
            final_result = train_network(
                model=model,
                x_train=x_train_full,
                y_train=y_train_full,
                x_eval=None,
                y_eval=None,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=context.device,
                settings=settings,
                amp=context.amp,
                stage="final",
                fold=fold_index,
                seed=seed,
                fingerprint=settings.fingerprint,
                schedule_epochs=settings.epochs,
                stop_epoch=best_epoch,
                patience=0,
                track_best=False,
                last_path=paths["final_last"],
                best_path=paths["final_last"],
                budget_check=lambda: check_time_budget(context, f"fold {fold_index} seed {seed} final"),
            )
            final_info = {
                "status": "complete",
                "epochs": final_epochs,
                "train_rows": int(len(train_index)),
                "elapsed_seconds": round(
                    float(sum(item["epoch_seconds"] for item in final_result["history"])), 2
                ),
                "completed_at": utc_now(),
            }
            atomic_write_json(paths["history"], probe_history + final_result["history"])
            context.state.update_fold_seed(fold_index, seed, {"final": final_info})
            LOGGER.info(
                "[fold %d][seed %d] FINAL refit complete | epochs=%d | train_rows=%d",
                fold_index,
                seed,
                final_epochs,
                len(train_index),
            )
        else:
            LOGGER.info("[fold %d][seed %d] final refit already complete", fold_index, seed)
        predictor_path = paths["final_last"]
    else:
        final_info = {
            "status": "skipped",
            "reason": "--no-refit-full",
            "completed_at": utc_now(),
        }
        context.state.update_fold_seed(fold_index, seed, {"final": final_info})
        predictor_path = paths["probe_best"]
        LOGGER.info("[fold %d][seed %d] --no-refit-full: using probe best model", fold_index, seed)

    probs_ready = (
        paths["val_probs"].exists()
        and paths["test_probs"].exists()
        and np.load(paths["val_probs"], mmap_mode="r").shape == (len(val_index), class_count)
        and np.load(paths["test_probs"], mmap_mode="r").shape == (len(context.test_meta), class_count)
    )
    if not probs_ready:
        set_torch_seed(seed + 90001 + 1009 * fold_index)
        model = SignalCNN(
            in_channels=2,
            class_count=class_count,
            base_channels=settings.base_channels,
            dropout=settings.dropout,
        ).to(context.device)
        checkpoint = load_torch_checkpoint(predictor_path)
        if checkpoint.get("fingerprint") != settings.fingerprint:
            raise RuntimeError(f"Predictor checkpoint {predictor_path} belongs to another configuration")
        model.load_state_dict(checkpoint["model_state"])
        val_probabilities = predict_network(
            model=model,
            x_cpu=x_val,
            device=context.device,
            batch_size=settings.batch_size,
            amp=context.amp,
        )
        test_probabilities = predict_network(
            model=model,
            x_cpu=x_test,
            device=context.device,
            batch_size=settings.batch_size,
            amp=context.amp,
        )
        atomic_save_npy(paths["val_probs"], val_probabilities)
        atomic_save_npy(paths["test_probs"], test_probabilities)
        LOGGER.info(
            "[fold %d][seed %d] predictions saved | val=%s test=%s",
            fold_index,
            seed,
            val_probabilities.shape,
            test_probabilities.shape,
        )
    else:
        val_probabilities = np.load(paths["val_probs"]).astype(np.float64)
        test_probabilities = np.load(paths["test_probs"]).astype(np.float64)

    metrics = compute_metrics(y[val_index], val_probabilities, competition.class_labels)
    meta_payload = {
        "fold": fold_index,
        "seed": seed,
        "status": "complete",
        "probe": probe_info,
        "final": final_info,
        "val_macro_f1": metrics["macro_f1"],
        "val_accuracy": metrics["accuracy"],
        "val_log_loss": metrics["log_loss"],
        "val_total_false_negatives": metrics["total_false_negatives"],
        "val_per_class": metrics["per_class"],
        "predictor": str(predictor_path),
        "val_probs": str(paths["val_probs"]),
        "test_probs": str(paths["test_probs"]),
        "completed_at": utc_now(),
    }
    atomic_write_json(paths["meta"], meta_payload)
    context.state.update_fold_seed(
        fold_index,
        seed,
        {
            "status": "complete",
            "probe": probe_info,
            "final": final_info,
            "val_macro_f1": metrics["macro_f1"],
            "val_accuracy": metrics["accuracy"],
            "val_log_loss": metrics["log_loss"],
            "predictor": str(predictor_path),
            "completed_at": utc_now(),
        },
    )
    print_metrics_block(
        f"[fold {fold_index} seed {seed}] OOF validation",
        metrics,
        competition.class_labels,
    )


def train_all_folds(context: CNNTrainContext) -> None:
    settings = context.settings
    for fold_index, (train_index, val_index) in enumerate(context.folds):
        LOGGER.info(
            "Fold %d | train=%d val=%d | val counts=%s",
            fold_index,
            len(train_index),
            len(val_index),
            np.bincount(
                context.y[val_index], minlength=len(context.competition.class_labels)
            ).tolist(),
        )
        for seed in settings.seeds:
            LOGGER.info("")
            LOGGER.info("=" * 78)
            LOGGER.info("FOLD %d/%d | SEED %d | device=%s", fold_index + 1, len(context.folds), seed, context.actual_device)
            LOGGER.info("=" * 78)
            train_fold_seed(context, fold_index, seed)


def collect_cnn_predictions(context: CNNTrainContext) -> dict[str, Any]:
    settings = context.settings
    class_count = len(context.competition.class_labels)
    oof = np.zeros((len(context.y), class_count), dtype=np.float64)
    oof_seed = {
        seed: np.zeros((len(context.y), class_count), dtype=np.float64) for seed in settings.seeds
    }
    test_probabilities: list[np.ndarray] = []
    fold_metrics: dict[str, Any] = {}
    for fold_index, (_, val_index) in enumerate(context.folds):
        fold_seed_probabilities: list[np.ndarray] = []
        for seed in settings.seeds:
            paths = fold_seed_paths(settings.run_dir, fold_index, seed)
            if not paths["val_probs"].exists() or not paths["test_probs"].exists():
                raise InterruptedTraining(
                    f"Missing CNN prediction artifacts for fold {fold_index} seed {seed}. "
                    "Rerun the same command to finish training."
                )
            val_probability = np.load(paths["val_probs"]).astype(np.float64)
            test_probability = np.load(paths["test_probs"]).astype(np.float64)
            if val_probability.shape != (len(val_index), class_count):
                raise RuntimeError(
                    f"Fold {fold_index} seed {seed} validation probabilities have shape "
                    f"{val_probability.shape}, expected {(len(val_index), class_count)}"
                )
            if test_probability.shape != (len(context.test_meta), class_count):
                raise RuntimeError(
                    f"Fold {fold_index} seed {seed} test probabilities have shape {test_probability.shape}"
                )
            val_probability = _normalise_probabilities(val_probability)
            test_probability = _normalise_probabilities(test_probability)
            fold_seed_probabilities.append(val_probability)
            oof_seed[seed][val_index] = val_probability
            test_probabilities.append(test_probability)
        fold_average = np.mean(np.stack(fold_seed_probabilities, axis=0), axis=0)
        oof[val_index] = fold_average
        metrics = compute_metrics(
            context.y[val_index], fold_average, context.competition.class_labels
        )
        fold_metrics[str(fold_index)] = {
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
            "min_class_recall": metrics["min_class_recall"],
            "total_false_negatives": metrics["total_false_negatives"],
            "per_class": metrics["per_class"],
        }
    if len(test_probabilities) != len(context.folds) * len(settings.seeds):
        raise RuntimeError("Internal error: incomplete CNN test prediction stack")
    if np.any(oof.sum(axis=1) <= 0):
        raise RuntimeError("Some OOF rows have no CNN predictions")
    test_average = _normalise_probabilities(np.mean(np.stack(test_probabilities, axis=0), axis=0))
    if not np.isfinite(test_average).all():
        raise RuntimeError("Averaged CNN test probabilities contain non-finite values")
    per_seed = {
        str(seed): float(
            f1_score(
                context.y,
                probabilities.argmax(axis=1),
                labels=np.arange(class_count),
                average="macro",
                zero_division=0,
            )
        )
        for seed, probabilities in oof_seed.items()
    }
    atomic_save_npy(settings.run_dir / "predictions" / "cnn_oof_probs.npy", oof)
    atomic_save_npy(settings.run_dir / "predictions" / "cnn_test_probs.npy", test_average)
    return {
        "oof": oof,
        "test": test_average,
        "fold_metrics": fold_metrics,
        "per_seed_oof_macro_f1": per_seed,
    }


# ---------------------------------------------------------------------------
# CatBoost alignment, stacking and honest candidate evaluation
# ---------------------------------------------------------------------------
def load_catboost_source(
    settings: CNNSettings,
    competition: CompetitionConfig,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    assignment: np.ndarray,
) -> dict[str, Any] | None:
    if settings.stack_source is None:
        return None
    source = Path(settings.stack_source)
    oof_path = source / "oof_predictions.parquet"
    test_path = source / "test_predictions.parquet"
    if not oof_path.exists() or not test_path.exists():
        message = (
            f"Stack source {source} is missing oof_predictions.parquet or test_predictions.parquet. "
            "Pass --no-stack to evaluate the CNN alone, or point --stack-source at a completed CatBoost run."
        )
        if settings.smoke:
            LOGGER.warning("%s Skipping stacking in smoke mode.", message)
            return None
        raise RuntimeError(message)

    oof_frame = pd.read_parquet(oof_path)
    test_frame = pd.read_parquet(test_path)
    id_column = competition.id_column
    probability_columns = [f"prob_{label}" for label in competition.class_labels]
    missing_oof = [column for column in [id_column, *probability_columns] if column not in oof_frame.columns]
    missing_test = [column for column in [id_column, *probability_columns] if column not in test_frame.columns]
    if missing_oof or missing_test:
        raise RuntimeError(
            f"Stack source is missing columns | oof={missing_oof} test={missing_test}"
        )
    for frame, name in ((oof_frame, "oof"), (test_frame, "test")):
        if frame[id_column].astype(str).duplicated().any():
            raise RuntimeError(f"Stack source {name} parquet contains duplicate ids")

    train_ids = train_meta[id_column].astype(str).tolist()
    test_ids = test_meta[id_column].astype(str).tolist()

    def align(frame: pd.DataFrame, ids: list[str], name: str) -> tuple[np.ndarray, pd.DataFrame]:
        indexed = frame.copy()
        indexed[id_column] = indexed[id_column].astype(str)
        indexed = indexed.set_index(id_column, drop=False)
        missing_ids = [identifier for identifier in ids if identifier not in indexed.index]
        if missing_ids:
            raise RuntimeError(
                f"Stack source {name} is missing {len(missing_ids)} requested ids "
                f"(first: {missing_ids[:3]})"
            )
        selected = indexed.loc[ids]
        probabilities = selected[probability_columns].to_numpy(dtype=np.float64)
        probabilities = _normalise_probabilities(probabilities)
        if not np.isfinite(probabilities).all():
            raise RuntimeError(f"Stack source {name} probabilities are not finite")
        return probabilities, selected

    cat_oof, cat_oof_rows = align(oof_frame, train_ids, "oof")
    cat_test, _ = align(test_frame, test_ids, "test")

    fold_match_fraction = None
    cat_folds = None
    if "fold" in cat_oof_rows.columns:
        cat_folds = cat_oof_rows["fold"].to_numpy(dtype=np.int64)
        fold_match_fraction = float((cat_folds == assignment).mean())
        if fold_match_fraction < 1.0:
            message = (
                f"CatBoost OOF fold assignment matches the CNN folds for only "
                f"{fold_match_fraction * 100:.2f}% of rows. Full-data runs must match exactly; "
                "this usually means the CatBoost source used a different split/subset."
            )
            if not settings.smoke and settings.max_train_rows is None:
                raise RuntimeError(message)
            LOGGER.warning("%s Continuing because this is a smoke/debug subset.", message)
        else:
            LOGGER.info("CatBoost OOF fold assignment matches the CNN folds for 100%% of rows")

    reference: dict[str, Any] = {}
    reference_path = source / "oof_metrics.json"
    if reference_path.exists():
        try:
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
        except Exception:
            reference = {}
    reference_selected_score: float | None = None
    if isinstance(reference, dict):
        selected_value = reference.get("selected")
        if isinstance(selected_value, dict):
            metrics = selected_value.get("metrics") or {}
            if metrics.get("macro_f1") is not None:
                reference_selected_score = float(metrics["macro_f1"])
        elif selected_value == "tuned":
            tuned = reference.get("tuned_nested") or {}
            if tuned.get("macro_f1") is not None:
                reference_selected_score = float(tuned["macro_f1"])
        else:
            untuned = reference.get("untuned") or {}
            if untuned.get("macro_f1") is not None:
                reference_selected_score = float(untuned["macro_f1"])
    LOGGER.info(
        "Loaded CatBoost stack source: %s | oof=%s | test=%s | fold_match=%s | reference=%s",
        source,
        cat_oof.shape,
        cat_test.shape,
        "n/a" if fold_match_fraction is None else f"{fold_match_fraction:.4f}",
        "n/a" if reference_selected_score is None else f"{reference_selected_score:.5f}",
    )
    return {
        "source": str(source),
        "oof": cat_oof,
        "test": cat_test,
        "oof_rows": cat_oof_rows,
        "fold_match_fraction": fold_match_fraction,
        "reference": reference,
        "reference_selected_macro_f1": reference_selected_score,
        "oof_path": str(oof_path),
        "test_path": str(test_path),
        "oof_sha256": sha256_file(oof_path),
        "test_sha256": sha256_file(test_path),
    }


def meta_features(cnn_probabilities: np.ndarray, cat_probabilities: np.ndarray) -> np.ndarray:
    epsilon = 1e-6
    cnn = np.clip(np.asarray(cnn_probabilities, dtype=np.float64), epsilon, 1.0)
    cat = np.clip(np.asarray(cat_probabilities, dtype=np.float64), epsilon, 1.0)
    return np.concatenate([cnn, cat, np.log(cnn), np.log(cat)], axis=1)


def fit_meta_model(features: np.ndarray, y: np.ndarray, stack_c: float):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(stack_c), max_iter=5000, solver="lbfgs"),
    )
    model.fit(features, y)
    return model


def meta_predict(model, features: np.ndarray, class_count: int) -> np.ndarray:
    raw = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(model.named_steps["logisticregression"].classes_, dtype=np.int64)
    aligned = np.zeros((len(features), class_count), dtype=np.float64)
    for column, class_index in enumerate(classes):
        aligned[:, int(class_index)] = raw[:, column]
    return _normalise_probabilities(aligned)


def nested_logistic_stack(
    cnn_oof: np.ndarray,
    cat_oof: np.ndarray,
    cnn_test: np.ndarray,
    cat_test: np.ndarray,
    y: np.ndarray,
    assignment: np.ndarray,
    class_count: int,
    stack_c: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_features = meta_features(cnn_oof, cat_oof)
    test_features = meta_features(cnn_test, cat_test)
    oof = np.zeros((len(y), class_count), dtype=np.float64)
    fold_details: dict[str, Any] = {}
    labels = np.arange(class_count)
    for fold_index in sorted(int(value) for value in np.unique(assignment) if value >= 0):
        held_out = assignment == fold_index
        fit_rows = ~held_out
        model = fit_meta_model(train_features[fit_rows], y[fit_rows], stack_c)
        oof[held_out] = meta_predict(model, train_features[held_out], class_count)
        fold_details[str(fold_index)] = {
            "fit_rows": int(fit_rows.sum()),
            "held_out_rows": int(held_out.sum()),
            "held_out_macro_f1": float(
                f1_score(
                    y[held_out],
                    oof[held_out].argmax(axis=1),
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    full_model = fit_meta_model(train_features, y, stack_c)
    test = meta_predict(full_model, test_features, class_count)
    return oof, test, {
        "stack_c": float(stack_c),
        "feature_count": int(train_features.shape[1]),
        "fold_details": fold_details,
        "full_model_train_rows": int(len(y)),
    }


def nested_probability_blend(
    oof_a: np.ndarray,
    oof_b: np.ndarray,
    test_a: np.ndarray,
    test_b: np.ndarray,
    y: np.ndarray,
    assignment: np.ndarray,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    labels = np.arange(class_count)
    grid = np.linspace(0.0, 1.0, 21)
    oof = np.zeros((len(y), class_count), dtype=np.float64)
    fold_alphas: dict[str, float] = {}
    for fold_index in sorted(int(value) for value in np.unique(assignment) if value >= 0):
        held_out = assignment == fold_index
        fit_rows = ~held_out
        scores = []
        for alpha in grid:
            blended = _normalise_probabilities(alpha * oof_a[fit_rows] + (1.0 - alpha) * oof_b[fit_rows])
            scores.append(
                float(
                    f1_score(
                        y[fit_rows],
                        blended.argmax(axis=1),
                        labels=labels,
                        average="macro",
                        zero_division=0,
                    )
                )
            )
        best_alpha = float(grid[int(np.argmax(scores))])
        fold_alphas[str(fold_index)] = best_alpha
        oof[held_out] = _normalise_probabilities(
            best_alpha * oof_a[held_out] + (1.0 - best_alpha) * oof_b[held_out]
        )
    full_scores = []
    for alpha in grid:
        blended = _normalise_probabilities(alpha * oof_a + (1.0 - alpha) * oof_b)
        full_scores.append(
            float(
                f1_score(
                    y,
                    blended.argmax(axis=1),
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            )
        )
    full_alpha = float(grid[int(np.argmax(full_scores))])
    test = _normalise_probabilities(full_alpha * test_a + (1.0 - full_alpha) * test_b)
    return oof, test, {
        "fold_alphas": fold_alphas,
        "full_alpha": full_alpha,
        "alpha_grid": grid.tolist(),
        "mean_nested_alpha": float(np.mean(list(fold_alphas.values()))),
    }


def evaluate_candidate(
    *,
    name: str,
    oof: np.ndarray,
    test: np.ndarray,
    y: np.ndarray,
    assignment: np.ndarray,
    class_labels: Sequence[str],
    settings: CNNSettings,
    bootstrap_seed: int,
) -> dict[str, Any]:
    class_count = len(class_labels)
    labels = np.arange(class_count)
    oof = _normalise_probabilities(oof)
    test = _normalise_probabilities(test)
    untuned_metrics = compute_metrics(y, oof, class_labels)
    nested = None
    final_tuning = None
    selected_strategy = "untuned"
    selected_bias = np.zeros(class_count, dtype=np.float64)
    honest_predictions = oof.argmax(axis=1).astype(np.int64)
    tuned_metrics = None
    if settings.tune_biases:
        nested = nested_bias_evaluation(
            oof,
            y,
            assignment,
            class_labels,
            recall_floor=settings.recall_floor,
        )
        tuned_metrics = nested["metrics"]
        final_tuning = tune_class_bias(
            oof,
            y,
            class_count,
            recall_floor=settings.recall_floor,
        )
        improvement = float(tuned_metrics["macro_f1"] - untuned_metrics["macro_f1"])
        LOGGER.info(
            "[%s] nested bias tuning delta: %+.5f | bias=%s",
            name,
            improvement,
            [round(float(value), 4) for value in final_tuning["bias"]],
        )
        if improvement > 1e-5 or settings.recall_floor > 0:
            selected_strategy = "tuned"
            selected_bias = np.asarray(final_tuning["bias"], dtype=np.float64)
            honest_predictions = np.asarray(nested["predictions"], dtype=np.int64)
        else:
            LOGGER.info("[%s] nested bias tuning did not improve; keeping unbiased predictions", name)
    honest_metrics = dict(tuned_metrics if selected_strategy == "tuned" and tuned_metrics else untuned_metrics)
    bootstrap = bootstrap_macro_f1_ci(y, honest_predictions, seed=int(bootstrap_seed), iterations=1000)
    honest_metrics["bootstrap_macro_f1"] = bootstrap
    test_unbiased = test.argmax(axis=1).astype(np.int64)
    test_predictions = (
        apply_class_bias(test, selected_bias) if selected_strategy == "tuned" else test_unbiased
    )
    print_metrics_block(f"CANDIDATE {name} UNTUNED", untuned_metrics, class_labels)
    if tuned_metrics is not None:
        print_metrics_block(f"CANDIDATE {name} BIAS-TUNED (honest nested)", tuned_metrics, class_labels)
    LOGGER.info(
        "CANDIDATE %s | untuned=%.5f | nested_tuned=%s | selected=%s | honest=%.5f | "
        "CI=[%.5f, %.5f] | test distribution=%s",
        name,
        untuned_metrics["macro_f1"],
        f"{tuned_metrics['macro_f1']:.5f}" if tuned_metrics else "n/a",
        selected_strategy,
        honest_metrics["macro_f1"],
        bootstrap["lower_95"],
        bootstrap["upper_95"],
        {
            str(label): int((test_predictions == index).sum())
            for index, label in enumerate(class_labels)
        },
    )
    return {
        "name": name,
        "oof": oof,
        "test": test,
        "untuned_metrics": untuned_metrics,
        "nested_tuned_metrics": tuned_metrics,
        "selected_strategy": selected_strategy,
        "selected_bias": selected_bias.tolist(),
        "honest_predictions": honest_predictions,
        "honest_metrics": honest_metrics,
        "bootstrap": bootstrap,
        "nested_fold_biases": nested["fold_biases"] if nested else [],
        "final_insample_tuning": (
            {
                "bias": final_tuning["bias"],
                "insample_macro_f1": final_tuning["insample_macro_f1"],
                "insample_min_recall": final_tuning["insample_min_recall"],
            }
            if final_tuning
            else None
        ),
        "test_predictions": test_predictions,
        "test_unbiased_predictions": test_unbiased,
    }


def evaluate_candidates(
    context: CNNTrainContext,
    cnn_oof: np.ndarray,
    cnn_test: np.ndarray,
    cat_data: dict[str, Any] | None,
) -> dict[str, Any]:
    settings = context.settings
    competition = context.competition
    labels = competition.class_labels
    candidates: dict[str, dict[str, Any]] = {}
    extras: dict[str, Any] = {}

    candidates["cnn"] = evaluate_candidate(
        name="cnn",
        oof=cnn_oof,
        test=cnn_test,
        y=context.y,
        assignment=context.assignment,
        class_labels=labels,
        settings=settings,
        bootstrap_seed=competition.seed + 17,
    )
    if cat_data is not None:
        candidates["catboost"] = evaluate_candidate(
            name="catboost",
            oof=cat_data["oof"],
            test=cat_data["test"],
            y=context.y,
            assignment=context.assignment,
            class_labels=labels,
            settings=settings,
            bootstrap_seed=competition.seed + 18,
        )
        reference_score = cat_data.get("reference_selected_macro_f1")
        if reference_score is not None:
            delta = abs(float(reference_score) - candidates["catboost"]["honest_metrics"]["macro_f1"])
            LOGGER.info(
                "CatBoost alignment sanity | reference=%.5f | re-evaluated=%.5f | delta=%.5f",
                float(reference_score),
                candidates["catboost"]["honest_metrics"]["macro_f1"],
                delta,
            )
            if delta > 0.002:
                LOGGER.warning(
                    "CatBoost re-evaluation differs from the source run by %.5f; check id/fold alignment",
                    delta,
                )
        stack_oof, stack_test, stack_details = nested_logistic_stack(
            cnn_oof,
            cat_data["oof"],
            cnn_test,
            cat_data["test"],
            context.y,
            context.assignment,
            len(labels),
            settings.stack_c,
        )
        candidates["stack_lr"] = evaluate_candidate(
            name="stack_lr",
            oof=stack_oof,
            test=stack_test,
            y=context.y,
            assignment=context.assignment,
            class_labels=labels,
            settings=settings,
            bootstrap_seed=competition.seed + 19,
        )
        extras["stack_lr"] = stack_details
        blend_oof, blend_test, blend_details = nested_probability_blend(
            cnn_oof,
            cat_data["oof"],
            cnn_test,
            cat_data["test"],
            context.y,
            context.assignment,
            len(labels),
        )
        candidates["blend"] = evaluate_candidate(
            name="blend",
            oof=blend_oof,
            test=blend_test,
            y=context.y,
            assignment=context.assignment,
            class_labels=labels,
            settings=settings,
            bootstrap_seed=competition.seed + 20,
        )
        extras["blend"] = blend_details
        extras["catboost_source"] = {
            "source": cat_data["source"],
            "fold_match_fraction": cat_data["fold_match_fraction"],
            "oof_sha256": cat_data["oof_sha256"],
            "test_sha256": cat_data["test_sha256"],
            "reference": cat_data.get("reference"),
            "reference_selected_macro_f1": cat_data.get("reference_selected_macro_f1"),
        }

    priority = {"catboost": 0, "blend": 1, "stack_lr": 2, "cnn": 3}
    ranked = sorted(
        candidates.values(),
        key=lambda item: (-float(item["honest_metrics"]["macro_f1"]), priority.get(item["name"], 99)),
    )
    selected = ranked[0]
    LOGGER.info("")
    LOGGER.info("CANDIDATE RANKING (honest OOF macro-F1):")
    for rank, candidate in enumerate(ranked, start=1):
        LOGGER.info(
            "  %d. %-9s honest=%.5f | untuned=%.5f | strategy=%s | CI=[%.5f, %.5f]",
            rank,
            candidate["name"],
            candidate["honest_metrics"]["macro_f1"],
            candidate["untuned_metrics"]["macro_f1"],
            candidate["selected_strategy"],
            candidate["bootstrap"]["lower_95"],
            candidate["bootstrap"]["upper_95"],
        )
    return {
        "candidates": candidates,
        "ranked_names": [candidate["name"] for candidate in ranked],
        "selected": selected,
        "extras": extras,
    }


# ---------------------------------------------------------------------------
# Outputs, submission and final report
# ---------------------------------------------------------------------------
def write_evaluation_outputs(
    context: CNNTrainContext,
    collected: dict[str, Any],
    evaluation: dict[str, Any],
    sample_submission: pd.DataFrame,
    class_counts: dict[str, int],
) -> dict[str, Any]:
    settings = context.settings
    competition = context.competition
    labels = competition.class_labels
    selected = evaluation["selected"]
    candidates = evaluation["candidates"]
    run_dir = settings.run_dir
    id_column = competition.id_column

    oof_frame = pd.DataFrame(
        {
            "id": context.train_meta[id_column].astype(str),
            "fold": context.assignment,
            "true_label": [labels[index] for index in context.y],
            "pred_cnn": [labels[index] for index in candidates["cnn"]["honest_predictions"]],
            "pred_selected": [labels[index] for index in selected["honest_predictions"]],
            "selected_candidate": selected["name"],
            "selected_strategy": selected["selected_strategy"],
        }
    )
    for name, candidate in candidates.items():
        if name != "cnn":
            oof_frame[f"pred_{name}"] = [labels[index] for index in candidate["honest_predictions"]]
        for index, label in enumerate(labels):
            oof_frame[f"prob_{name}_{label}"] = candidate["oof"][:, index]
    oof_frame.to_parquet(run_dir / "oof_predictions.parquet", index=False)

    test_frame = pd.DataFrame(
        {
            "id": context.test_meta[id_column].astype(str),
            "pred_cnn": [labels[index] for index in candidates["cnn"]["test_predictions"]],
            "pred_selected": [labels[index] for index in selected["test_predictions"]],
            "selected_candidate": selected["name"],
            "selected_strategy": selected["selected_strategy"],
        }
    )
    for name, candidate in candidates.items():
        if name != "cnn":
            test_frame[f"pred_{name}"] = [labels[index] for index in candidate["test_predictions"]]
        for index, label in enumerate(labels):
            test_frame[f"prob_{name}_{label}"] = candidate["test"][:, index]
    test_frame.to_parquet(run_dir / "test_predictions.parquet", index=False)

    candidate_payload = {
        "selection_rule": "maximum honest OOF macro-F1 (nested bias tuning, then candidate ranking)",
        "selected_candidate": selected["name"],
        "selected_strategy": selected["selected_strategy"],
        "ranked_names": evaluation["ranked_names"],
        "per_seed_cnn_oof_macro_f1": collected["per_seed_oof_macro_f1"],
        "cnn_fold_metrics": collected["fold_metrics"],
        "candidates": {
            name: {
                "untuned": candidate["untuned_metrics"],
                "nested_tuned": candidate["nested_tuned_metrics"],
                "selected_strategy": candidate["selected_strategy"],
                "selected_bias": candidate["selected_bias"],
                "honest_metrics": candidate["honest_metrics"],
                "bootstrap": candidate["bootstrap"],
                "nested_fold_biases": candidate["nested_fold_biases"],
                "final_insample_tuning": candidate["final_insample_tuning"],
                "test_label_distribution": {
                    str(label): int((candidate["test_predictions"] == index).sum())
                    for index, label in enumerate(labels)
                },
            }
            for name, candidate in candidates.items()
        },
        "extras": evaluation["extras"],
    }
    atomic_write_json(run_dir / "candidate_scores.json", candidate_payload)
    atomic_write_json(
        run_dir / "oof_metrics.json",
        {
            "selected_candidate": selected["name"],
            "selected": {
                "strategy": selected["selected_strategy"],
                "metrics": selected["honest_metrics"],
            },
            "cnn_untuned": candidates["cnn"]["untuned_metrics"],
            "cnn_per_seed_macro_f1": collected["per_seed_oof_macro_f1"],
            "cnn_fold_metrics": collected["fold_metrics"],
            "candidates": {
                name: {
                    "untuned_macro_f1": candidate["untuned_metrics"]["macro_f1"],
                    "nested_tuned_macro_f1": (
                        candidate["nested_tuned_metrics"]["macro_f1"]
                        if candidate["nested_tuned_metrics"]
                        else None
                    ),
                    "selected_strategy": candidate["selected_strategy"],
                    "honest_macro_f1": candidate["honest_metrics"]["macro_f1"],
                }
                for name, candidate in candidates.items()
            },
        },
    )
    atomic_write_json(
        run_dir / "class_bias.json",
        {
            "selected_candidate": selected["name"],
            "selected_strategy": selected["selected_strategy"],
            "selected_bias": selected["selected_bias"],
            "nested_fold_biases": selected["nested_fold_biases"],
            "final_insample_tuning": selected["final_insample_tuning"],
            "recall_floor": settings.recall_floor,
            "candidates": {
                name: {
                    "selected_strategy": candidate["selected_strategy"],
                    "selected_bias": candidate["selected_bias"],
                    "nested_fold_biases": candidate["nested_fold_biases"],
                    "honest_macro_f1": candidate["honest_metrics"]["macro_f1"],
                }
                for name, candidate in candidates.items()
            },
        },
    )

    submission_context = SimpleNamespace(
        settings=SimpleNamespace(run_dir=run_dir),
        competition=competition,
        test_meta=context.test_meta,
    )
    submission = write_submission(
        submission_context,
        selected["test_predictions"],
        settings.submission_name,
        sample_submission,
    )
    unbiased_submission = write_submission(
        submission_context,
        selected["test_unbiased_predictions"],
        settings.submission_name,
        sample_submission,
        suffix="unbiased",
    )
    LOGGER.info("Submission validated: %s", submission)
    LOGGER.info("Unbiased audit submission: %s", unbiased_submission["path"])
    total_train_rows = max(1, sum(int(value) for value in class_counts.values()))
    total_test_rows = max(1, len(context.test_meta))
    for label in labels:
        expected_fraction = float(class_counts[str(label)]) / total_train_rows
        predicted_fraction = float(submission["label_distribution"][str(label)]) / total_test_rows
        if abs(predicted_fraction - expected_fraction) > 0.10:
            LOGGER.warning(
                "TEST DISTRIBUTION | %s predicted %.3f vs train prior %.3f",
                label,
                predicted_fraction,
                expected_fraction,
            )

    total_seconds = time.perf_counter() - context.started_at
    probe_seconds = sum(
        float(entry.get("probe", {}).get("elapsed_seconds", 0.0))
        for fold_entry in context.state.data.get("fold_seeds", {}).values()
        for entry in fold_entry.values()
    )
    final_seconds = sum(
        float(entry.get("final", {}).get("elapsed_seconds", 0.0))
        for fold_entry in context.state.data.get("fold_seeds", {}).values()
        for entry in fold_entry.values()
    )
    permutation_seconds = float(
        context.state.data.get("sanity", {}).get("permutation", {}).get("elapsed_seconds", 0.0)
    )
    reference = evaluation["extras"].get("catboost_source", {})
    reference_score = (
        reference.get("reference_selected_macro_f1") if isinstance(reference, dict) else None
    )
    selected_score = float(selected["honest_metrics"]["macro_f1"])
    cnn_score = float(candidates["cnn"]["honest_metrics"]["macro_f1"])
    dummy_score = summary_dummy_score(context)
    cnn_gate_margin = float(candidates["cnn"]["untuned_metrics"]["macro_f1"]) - dummy_score
    if reference_score is not None:
        comparison = {
            "reference_catboost_oof_macro_f1": float(reference_score),
            "selected_minus_reference": selected_score - float(reference_score),
            "cnn_minus_reference": cnn_score - float(reference_score),
        }
    else:
        comparison = {
            "reference_catboost_oof_macro_f1": None,
            "selected_minus_reference": None,
            "cnn_minus_reference": None,
        }
    summary = {
        "status": "complete",
        "script_version": SCRIPT_VERSION,
        "completed_at": utc_now(),
        "dataset_fingerprint": context.dataset_fingerprint,
        "device": context.actual_device,
        "settings": settings.to_public_dict(),
        "class_labels": list(labels),
        "class_counts": class_counts,
        "model": {
            "architecture": "SignalCNN (6 conv layers, global avg+max pool)",
            "input_channels": ["per_row_zscore_raw", "per_row_zscore_first_difference"],
            "batch_size": settings.batch_size,
            "epochs": settings.epochs,
            "early_stopping_epochs": settings.early_stopping_epochs,
            "base_channels": settings.base_channels,
            "parameters": getattr(context, "parameter_count", None),
        },
        "cnn": {
            "untuned": candidates["cnn"]["untuned_metrics"],
            "nested_tuned": candidates["cnn"]["nested_tuned_metrics"],
            "honest": candidates["cnn"]["honest_metrics"],
            "per_seed_macro_f1": collected["per_seed_oof_macro_f1"],
            "fold_metrics": collected["fold_metrics"],
        },
        "candidates": {
            name: {
                "untuned_macro_f1": candidate["untuned_metrics"]["macro_f1"],
                "nested_tuned_macro_f1": (
                    candidate["nested_tuned_metrics"]["macro_f1"]
                    if candidate["nested_tuned_metrics"]
                    else None
                ),
                "selected_strategy": candidate["selected_strategy"],
                "honest_macro_f1": candidate["honest_metrics"]["macro_f1"],
                "selected_bias": candidate["selected_bias"],
                "test_label_distribution": {
                    str(label): int((candidate["test_predictions"] == index).sum())
                    for index, label in enumerate(labels)
                },
            }
            for name, candidate in candidates.items()
        },
        "selected": {
            "candidate": selected["name"],
            "strategy": selected["selected_strategy"],
            "honest_metrics": selected["honest_metrics"],
            "bootstrap": selected["bootstrap"],
            "selected_bias": selected["selected_bias"],
            "comparison_to_catboost_reference": comparison,
        },
        "hard_gates": {
            "split_first": True,
            "dummy_oof_macro_f1": dummy_score,
            "permutation": context.state.data.get("sanity", {}).get("permutation"),
            "cnn_oof_macro_f1": float(candidates["cnn"]["untuned_metrics"]["macro_f1"]),
            "cnn_minus_dummy": cnn_gate_margin,
            "cnn_beats_dummy": bool(cnn_gate_margin > 0.05),
        },
        "stacking": evaluation["extras"],
        "submission": submission,
        "submission_unbiased": unbiased_submission,
        "timings": {
            "total_seconds": round(total_seconds, 2),
            "probe_seconds": round(probe_seconds, 2),
            "final_seconds": round(final_seconds, 2),
            "permutation_seconds": round(permutation_seconds, 2),
        },
        "audit_files": [
            str(run_dir / "audits" / "metadata_audit.json"),
            str(run_dir / "audits" / "audit.json"),
        ],
    }
    atomic_write_json(run_dir / "summary.json", summary)
    context.state.data["selected_candidate"] = selected["name"]
    context.state.data["selected_strategy"] = selected["selected_strategy"]
    context.state.data["selected_honest_macro_f1"] = selected_score
    context.state.data["candidate_macro_f1"] = {
        name: float(candidate["honest_metrics"]["macro_f1"]) for name, candidate in candidates.items()
    }
    context.state.data["submission"] = submission
    context.state.data["submission_unbiased"] = unbiased_submission
    context.state.data["summary_path"] = str(run_dir / "summary.json")
    context.state.mark_status("complete")
    return summary


def summary_dummy_score(context: CNNTrainContext) -> float:
    return float(context.state.data.get("sanity", {}).get("dummy", {}).get("macro_f1", 0.0))


def print_final_report(
    context: CNNTrainContext,
    collected: dict[str, Any],
    evaluation: dict[str, Any],
    dummy: dict[str, Any],
    submission: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    competition = context.competition
    selected = evaluation["selected"]
    candidates = evaluation["candidates"]
    reference = summary["selected"]["comparison_to_catboost_reference"]
    log_section("FINAL HONEST REPORT")
    LOGGER.info(
        "Device: %s | total wall time: %s | rows=%d",
        context.actual_device,
        format_seconds(summary["timings"]["total_seconds"]),
        len(context.y),
    )
    LOGGER.info(
        "CNN OOF macro-F1 | untuned=%.5f | honest after nested bias tuning=%.5f | per-seed=%s",
        candidates["cnn"]["untuned_metrics"]["macro_f1"],
        candidates["cnn"]["honest_metrics"]["macro_f1"],
        {key: round(float(value), 5) for key, value in collected["per_seed_oof_macro_f1"].items()},
    )
    for name in evaluation["ranked_names"]:
        candidate = candidates[name]
        LOGGER.info(
            "  %-9s honest=%.5f | untuned=%.5f | strategy=%-7s | CI=[%.5f, %.5f]",
            name,
            candidate["honest_metrics"]["macro_f1"],
            candidate["untuned_metrics"]["macro_f1"],
            candidate["selected_strategy"],
            candidate["bootstrap"]["lower_95"],
            candidate["bootstrap"]["upper_95"],
        )
    LOGGER.info(
        "SELECTED: %s | strategy=%s | honest OOF macro-F1=%.5f | CI=[%.5f, %.5f]",
        selected["name"],
        selected["selected_strategy"],
        selected["honest_metrics"]["macro_f1"],
        selected["bootstrap"]["lower_95"],
        selected["bootstrap"]["upper_95"],
    )
    LOGGER.info(
        "Dummy OOF macro-F1: %.5f | permutation gate: %s",
        dummy["macro_f1"],
        context.state.data.get("sanity", {}).get("permutation", {}).get("passed"),
    )
    if reference.get("reference_catboost_oof_macro_f1") is not None:
        LOGGER.info(
            "CatBoost reference: %.5f | selected delta=%+.5f | CNN delta=%+.5f",
            reference["reference_catboost_oof_macro_f1"],
            reference["selected_minus_reference"],
            reference["cnn_minus_reference"],
        )
        if selected["name"] == "catboost":
            LOGGER.warning(
                "CNN/stacking did not beat the CatBoost reference. Keep the existing run_prod_v2 submission."
            )
        elif reference["selected_minus_reference"] > 0:
            LOGGER.info(
                "Selected pipeline improves the honest CatBoost OOF by %+.5f. "
                "Treat the public LB as a noisy 30%% sample and inspect the private-LB risk.",
                reference["selected_minus_reference"],
            )
        else:
            LOGGER.warning(
                "Selected pipeline is not better than CatBoost by honest OOF; prefer run_prod_v2."
            )
    LOGGER.info(
        "Submission: %s | rows=%d | SHA256=%s",
        submission["path"],
        submission["rows"],
        submission["sha256"],
    )
    LOGGER.info("Submission label distribution: %s", submission["label_distribution"])
    if context.settings.smoke:
        LOGGER.warning(
            "SMOKE MODE: these scores are plumbing checks on %d rows, not leaderboard estimates.",
            len(context.y),
        )
    LOGGER.info("Artifacts: %s", context.settings.run_dir)


def _quote_argument(argument: str) -> str:
    return f'"{argument}"' if " " in argument else argument


def resume_command() -> str:
    arguments: list[str] = []
    skip_next = False
    for argument in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if argument == "--fresh":
            continue
        if argument == "--time-budget-minutes":
            skip_next = True
            continue
        if argument.startswith("--time-budget-minutes="):
            continue
        arguments.append(argument)
    script = Path(__file__).resolve()
    return " ".join(
        [_quote_argument(sys.executable), _quote_argument(str(script)), *map(_quote_argument, arguments)]
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        competition = load_competition_config(resolve_path(str(args.config)))
        settings = build_settings(args, competition)
    except Exception as error:
        sys.stderr.write(f"Configuration error: {error}\n")
        return 2
    if torch is None:
        sys.stderr.write(
            "torch is not installed. Install a CUDA build, e.g. "
            "python -m pip install torch --index-url https://download.pytorch.org/whl/cu130\n"
        )
        return 2
    if (
        settings.stack_source is not None
        and not (settings.stack_source / "oof_predictions.parquet").exists()
        and not settings.smoke
    ):
        sys.stderr.write(
            f"Stack source {settings.stack_source} has no oof_predictions.parquet. "
            "Use --no-stack or pass a valid --stack-source.\n"
        )
        return 2

    prepare_run_dir(settings)
    original_stdout, original_stderr = configure_logging(settings.run_dir / "logs" / "train.log")
    started_at = time.perf_counter()
    state: StateStore | None = None
    try:
        set_global_seeds(competition.seed)
        torch.manual_seed(competition.seed)
        log_section("FACTORY DOCTOR 1D-CNN + CATBOOST STACKER")
        LOGGER.info("Script version: %s", SCRIPT_VERSION)
        LOGGER.info("Repository: %s", REPO_ROOT)
        LOGGER.info("Competition config: %s", competition.path)
        LOGGER.info("Run directory: %s", settings.run_dir)
        LOGGER.info("Settings: %s", json.dumps(settings.to_public_dict(), sort_keys=True))
        LOGGER.info(
            "Leakage protocol: split-first stratified CV | per-row signal normalisation | "
            "inner-holdout early stopping | optional full-fold refit | test never fitted"
        )
        if settings.smoke:
            LOGGER.warning(
                "SMOKE MODE: subset=%s folds=%d seeds=%s epochs=%d | scores are plumbing-only",
                settings.max_train_rows,
                settings.n_splits,
                list(settings.seeds),
                settings.epochs,
            )

        dataset_fingerprint = compute_dataset_fingerprint(competition)
        LOGGER.info("Dataset fingerprint: %s", dataset_fingerprint)
        train_meta_full, test_meta, bearings, sample_submission = load_tables(competition)
        train_meta_full = train_meta_full.reset_index(drop=True)
        test_meta = test_meta.reset_index(drop=True)
        audit = audit_metadata(train_meta_full, test_meta, sample_submission, competition, bearings)
        for warning in audit["warnings"]:
            LOGGER.warning("AUDIT | %s", warning)
        atomic_write_json(settings.run_dir / "audits" / "metadata_audit.json", audit)
        LOGGER.info(
            "Metadata audit passed | train=%d test=%d | class counts=%s",
            len(train_meta_full),
            len(test_meta),
            audit["class_counts"],
        )

        class_to_index = {label: index for index, label in enumerate(competition.class_labels)}
        y_mapped = train_meta_full[competition.target_column].astype(str).map(class_to_index)
        if y_mapped.isna().any():
            raise RuntimeError("Target encoding produced missing labels")
        y_full = y_mapped.to_numpy(dtype=np.int64)
        if settings.max_train_rows is not None and settings.max_train_rows < len(y_full):
            subset_indices = stratified_subset_indices(y_full, settings.max_train_rows, competition.seed)
            LOGGER.warning(
                "SMOKE/DEBUG SUBSET: using %d of %d training rows (stratified)",
                len(subset_indices),
                len(y_full),
            )
        else:
            subset_indices = np.arange(len(y_full), dtype=np.int64)
        train_meta = train_meta_full.iloc[subset_indices].reset_index(drop=True)
        y = y_full[subset_indices]

        log_section("SPLIT-FIRST PROTOCOL")
        LOGGER.info(
            "Creating %d stratified folds BEFORE loading or transforming signal channels",
            settings.n_splits,
        )
        folds, assignment = build_splits(y, settings.n_splits, competition.seed)
        save_splits(
            settings.run_dir,
            folds,
            y,
            competition.class_labels,
            subset_indices,
            subset_applied=len(subset_indices) != len(y_full),
        )
        dummy = dummy_oof_baseline(y, folds, len(competition.class_labels), competition.class_labels)
        print_metrics_block("DUMMY OOF (fold prior)", dummy, competition.class_labels)

        state = StateStore(
            settings.run_dir / "state.json",
            settings.fingerprint,
            settings.to_public_dict(),
        )
        saved_fingerprint = state.data.get("dataset_fingerprint")
        if saved_fingerprint and saved_fingerprint != dataset_fingerprint:
            raise RuntimeError(
                "Dataset files changed since this run directory was created. Use --fresh or a new --run-dir."
            )
        state.data["dataset_fingerprint"] = dataset_fingerprint
        state.data["competition_config"] = str(competition.path)
        state.data["class_labels"] = list(competition.class_labels)
        state.data["class_counts"] = audit["class_counts"]
        state.data["sanity"]["dummy"] = dummy
        state.save()

        LOGGER.info("Loading signal arrays...")
        train_signals, test_signals = load_signals(
            competition,
            train_rows_full=len(train_meta_full),
            test_rows_full=len(test_meta),
            subset_indices=subset_indices,
        )
        LOGGER.info(
            "Signals loaded | train=%s test=%s | dtype=%s",
            train_signals.shape,
            test_signals.shape,
            train_signals.dtype,
        )
        signal_audit = audit_signals(train_signals, test_signals, y, competition.class_labels)
        for warning in signal_audit["warnings"]:
            LOGGER.warning("SIGNAL AUDIT | %s", warning)
        audit["signals"] = signal_audit
        atomic_write_json(settings.run_dir / "audits" / "audit.json", audit)

        LOGGER.info("Building per-row normalised raw + first-difference channels...")
        train_channels = make_torch_tensor(build_input_channels(train_signals, "train"))
        test_channels = make_torch_tensor(build_input_channels(test_signals, "test"))
        del train_signals, test_signals
        gc.collect()

        device = resolve_torch_device(settings.device, state)
        amp = setup_torch(settings, device)
        state.data["device"] = str(device)
        state.data["amp"] = bool(amp)
        state.save()
        LOGGER.info("Torch device: %s | AMP: %s", device, amp)

        probe_model = SignalCNN(
            in_channels=2,
            class_count=len(competition.class_labels),
            base_channels=settings.base_channels,
            dropout=settings.dropout,
        )
        parameter_count = int(sum(parameter.numel() for parameter in probe_model.parameters()))
        del probe_model
        LOGGER.info("CNN parameters: %s", f"{parameter_count:,}")

        context = CNNTrainContext(
            settings=settings,
            competition=competition,
            y=y,
            folds=folds,
            assignment=assignment,
            train_meta=train_meta,
            test_meta=test_meta,
            train_source_indices=subset_indices,
            dataset_fingerprint=dataset_fingerprint,
            train_channels=train_channels,
            test_channels=test_channels,
            state=state,
            device=device,
            amp=amp,
            actual_device=str(device),
            started_at=started_at,
        )
        context.parameter_count = parameter_count

        log_section("SHUFFLED-TARGET GATE")
        run_permutation_gate(context)

        log_section("CNN TRAINING")
        train_all_folds(context)

        log_section("CNN OUT-OF-FOLD EVALUATION")
        collected = collect_cnn_predictions(context)
        for seed, score in collected["per_seed_oof_macro_f1"].items():
            LOGGER.info("Seed %s CNN OOF macro-F1: %.5f", seed, score)
        cnn_metrics = compute_metrics(y, collected["oof"], competition.class_labels)
        print_metrics_block("CNN OOF UNTUNED", cnn_metrics, competition.class_labels)
        if float(cnn_metrics["macro_f1"]) <= float(dummy["macro_f1"]) + 0.05:
            raise RuntimeError(
                "Hard gate failed: the CNN does not beat the dummy baseline by 0.05 macro-F1"
            )
        LOGGER.info(
            "Dummy-vs-CNN macro-F1 delta: %+.5f",
            float(cnn_metrics["macro_f1"] - dummy["macro_f1"]),
        )

        log_section("STACKING AND CANDIDATE EVALUATION")
        cat_data = load_catboost_source(settings, competition, train_meta, test_meta, assignment)
        evaluation = evaluate_candidates(context, collected["oof"], collected["test"], cat_data)

        log_section("SUBMISSION")
        summary = write_evaluation_outputs(
            context,
            collected,
            evaluation,
            sample_submission,
            audit["class_counts"],
        )
        print_final_report(
            context,
            collected,
            evaluation,
            dummy,
            summary["submission"],
            summary,
        )
        return 0

    except (KeyboardInterrupt, InterruptedTraining) as error:
        LOGGER.warning("")
        LOGGER.warning("TRAINING INTERRUPTED: %s", error or "user pressed Ctrl+C")
        if state is not None:
            state.mark_status("interrupted")
        LOGGER.warning("Progress and checkpoints are saved. Resume with the exact command below:")
        LOGGER.warning("%s", resume_command())
        return 130
    except Exception:
        LOGGER.exception("TRAINING FAILED")
        if state is not None:
            state.mark_status("failed")
        LOGGER.error("Artifacts and checkpoints were preserved in %s", settings.run_dir)
        LOGGER.error("After fixing the cause, resume with: %s", resume_command())
        return 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            logging.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())




