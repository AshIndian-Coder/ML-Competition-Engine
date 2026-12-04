#!/usr/bin/env python
"""Order-synchronous spectrum encoder for Factory Doctor.

This is the representation-learning companion to the raw-waveform CNN.  It
uses fixed-Hz and RPM-normalized spectra plus three bearing-envelope spectra,
then pretrains the encoder with masked-spectrum reconstruction before
fine-tuning the classifier.

Validation protocol
-------------------
* The same five outer folds as run_cnn/run_prod_v2 are created before fitting.
* Every spectral input is computed independently per row.
* Tabular scaling and category levels are fitted on each outer training fold.
* Masked-spectrum pretraining uses only that outer training fold.  Test rows
  are never used for pretraining, normalization, early stopping or selection.
* Early stopping uses an inner holdout, never the outer validation fold.
* Dummy and shuffled-target gates are hard checks.
* Every epoch checkpoints model, optimizer, AMP scaler and RNG state.  Finished
  folds save their OOF/test probabilities and are skipped on resume.

Smoke (plumbing only):

    .venv\\Scripts\\python.exe scripts\\train_factory_doctor_spectrum.py --smoke --fresh --device cpu --run-dir artifacts\\factory_doctor\\smoke_spectrum

Full GPU run:

    .venv\\Scripts\\python.exe scripts\\train_factory_doctor_spectrum.py --run-dir artifacts\\factory_doctor\\run_spectrum --device gpu --fresh
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from ml_engine.features.factory_doctor_spectrum import (  # noqa: E402
    OrderSpectrumConfig,
    build_order_spectrum,
)
from train_factory_doctor import (  # noqa: E402
    DEFAULT_CONFIG,
    _normalise_probabilities,
    apply_class_bias,
    atomic_save_npy,
    atomic_write_json,
    bootstrap_macro_f1_ci,
    build_splits,
    compute_metrics,
    dummy_oof_baseline,
    format_seconds,
    load_competition_config,
    load_tables,
    nested_bias_evaluation,
    set_global_seeds,
    sha256_file,
    sha256_text,
    stratified_subset_indices,
    tune_class_bias,
    utc_now,
)
from train_factory_doctor_cnn import (  # noqa: E402
    capture_rng_state,
    class_weight_array,
    inner_split_indices,
    load_torch_checkpoint,
    lr_at_epoch,
    restore_rng_state,
    save_torch_checkpoint,
)

LOGGER = logging.getLogger("factory_doctor.spectrum")
NUMERIC_COLUMNS = ("rpm", "load_pct", "power_kw", "age_years", "temperature_c")
CATEGORICAL_COLUMNS = ("machine_type", "bearing_model", "sensor_mount")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="artifacts/factory_doctor/run_spectrum")
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--permutation-epochs", type=int, default=6)
    parser.add_argument("--inner-holdout", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--class-weight-power", type=float, default=0.25)
    parser.add_argument("--mask-prob", type=float, default=0.80)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-pretrain", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "gpu" if torch.cuda.is_available() else "cpu"
    if requested == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("--device gpu requested but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cpu")


def autocast(device: torch.device, enabled: bool):
    return torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda"
    )


def make_scaler(enabled: bool):
    return torch.amp.GradScaler("cuda", enabled=enabled)


def raw_numeric_features(
    metadata: pd.DataFrame, bearings: pd.DataFrame
) -> np.ndarray:
    reference = bearings.set_index("bearing_model")
    models = metadata["bearing_model"].astype(str)
    orders = reference.loc[
        models, ["bpfo_order", "bpfi_order", "bsf_order", "ftf_order"]
    ].to_numpy(dtype=np.float64)
    numeric = metadata.loc[:, NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
    shaft_hz = metadata["rpm"].to_numpy(dtype=np.float64) / 60.0
    extras = [shaft_hz]
    for multiple in (1.0, 2.0, 3.0):
        extras.append(
            np.minimum(
                np.abs(multiple * shaft_hz - 50.0),
                np.abs(multiple * shaft_hz - 100.0),
            )
        )
    result = np.column_stack([numeric, orders, *extras]).astype(np.float32)
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


def fold_tabular_features(
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    train_numeric: np.ndarray,
    test_numeric: np.ndarray,
    outer_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit metadata scaling/categories on outer_train only."""
    levels = {
        column: sorted(train_meta.iloc[outer_train][column].astype(str).unique().tolist())
        for column in CATEGORICAL_COLUMNS
    }

    def one_hot(metadata: pd.DataFrame) -> np.ndarray:
        blocks = []
        for column in CATEGORICAL_COLUMNS:
            values = metadata[column].astype(str).to_numpy()
            blocks.append(
                np.stack([(values == level).astype(np.float32) for level in levels[column]], axis=1)
            )
        return np.concatenate(blocks, axis=1)

    mean = train_numeric[outer_train].mean(axis=0)
    std = train_numeric[outer_train].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    train_scaled = (train_numeric - mean) / std
    test_scaled = (test_numeric - mean) / std
    train_tab = np.concatenate([train_scaled, one_hot(train_meta)], axis=1).astype(np.float32)
    test_tab = np.concatenate([test_scaled, one_hot(test_meta)], axis=1).astype(np.float32)
    np.clip(train_tab, -12.0, 12.0, out=train_tab)
    np.clip(test_tab, -12.0, 12.0, out=test_tab)
    return train_tab, test_tab, {"numeric_mean": mean.tolist(), "numeric_std": std.tolist(), "levels": levels}


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SpectrumEncoder(nn.Module):
    def __init__(self, in_channels: int, base: int, embedding_dim: int) -> None:
        super().__init__()
        self.stem = ConvNormAct(in_channels, base, 9)
        self.stage1 = nn.Sequential(ConvNormAct(base, base, 7), nn.MaxPool1d(2))
        self.stage2 = nn.Sequential(
            ConvNormAct(base, 2 * base, 5),
            ConvNormAct(2 * base, 2 * base, 5),
            nn.MaxPool1d(2),
        )
        self.stage3 = nn.Sequential(
            ConvNormAct(2 * base, 4 * base, 3),
            ConvNormAct(4 * base, 4 * base, 3),
            nn.MaxPool1d(2),
        )
        self.projection = nn.Sequential(nn.Linear(8 * base, embedding_dim), nn.SiLU(inplace=True))

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        pooled = torch.cat(
            [F.adaptive_avg_pool1d(x, 1).flatten(1), F.adaptive_max_pool1d(x, 1).flatten(1)],
            dim=1,
        )
        return self.projection(pooled)


class MaskedSpectrumAutoencoder(nn.Module):
    def __init__(self, in_channels: int, points: int, base: int, embedding_dim: int) -> None:
        super().__init__()
        self.encoder = SpectrumEncoder(in_channels, base, embedding_dim)
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.SiLU(inplace=True),
            nn.Linear(512, in_channels * points),
        )
        self.shape = (in_channels, points)

    def forward(self, x):
        embedding = self.encoder(x)
        return self.decoder(embedding).reshape(-1, *self.shape)


class SpectrumClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        tabular_dim: int,
        class_count: int,
        base: int,
        embedding_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = SpectrumEncoder(in_channels, base, embedding_dim)
        self.tabular = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(embedding_dim + 32, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, class_count),
        )

    def forward(self, spectrum, tabular):
        embedding = self.encoder(spectrum)
        tab_embedding = self.tabular(tabular)
        return self.head(torch.cat([embedding, tab_embedding], dim=1))


def random_span_mask(x, probability: float, max_width: int = 40):
    rows, channels, points = x.shape
    starts = torch.randint(0, points, (rows, channels, 1), device=x.device)
    widths = torch.randint(4, max_width + 1, (rows, channels, 1), device=x.device)
    positions = torch.arange(points, device=x.device).reshape(1, 1, points)
    spans = (positions >= starts) & (positions < starts + widths)
    selected = torch.rand(rows, 1, 1, device=x.device) < probability
    mask = spans & selected
    return x.masked_fill(mask, 0.0), mask


def augment_classifier_batch(x):
    if torch.rand((), device=x.device) < 0.5:
        x = x + 0.01 * torch.randn_like(x)
    if torch.rand((), device=x.device) < 0.35:
        x, _ = random_span_mask(x, probability=1.0, max_width=20)
    return x


def set_optimizer_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def pretrain_encoder(
    *,
    spec: torch.Tensor,
    outer_train: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    amp: bool,
    fold_index: int,
    fold_dir: Path,
    fingerprint: str,
) -> dict[str, torch.Tensor]:
    if args.no_pretrain or args.pretrain_epochs <= 0:
        return {}
    model = MaskedSpectrumAutoencoder(
        spec.shape[1], spec.shape[2], args.base_channels, args.embedding_dim
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.pretrain_lr, weight_decay=args.weight_decay
    )
    scaler = make_scaler(amp)
    last_path = fold_dir / "pretrain_last.pt"
    start_epoch = 0
    history = []
    if last_path.exists():
        checkpoint = load_torch_checkpoint(last_path, map_location=device)
        if checkpoint.get("fingerprint") != fingerprint:
            raise RuntimeError(f"Pretrain checkpoint mismatch: {last_path}; use --fresh")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        restore_rng_state(checkpoint)
        start_epoch = int(checkpoint["epoch"]) + 1
        history = list(checkpoint.get("history", []))
        LOGGER.info("[fold %d][pretrain] resume at epoch %d", fold_index, start_epoch + 1)

    rows_total = len(outer_train)
    for epoch in range(start_epoch, args.pretrain_epochs):
        epoch_started = time.perf_counter()
        lr = lr_at_epoch(epoch, args.pretrain_epochs, args.pretrain_lr, 1.0, 0.05)
        set_optimizer_lr(optimizer, lr)
        model.train()
        order = torch.randperm(rows_total)
        total_loss = 0.0
        total_rows = 0
        steps = math.ceil(rows_total / args.batch_size)
        for step, start in enumerate(range(0, rows_total, args.batch_size), start=1):
            relative = order[start : start + args.batch_size].numpy()
            rows = outer_train[relative]
            xb = spec[torch.from_numpy(rows)].to(device, non_blocking=True)
            masked, mask = random_span_mask(xb, args.mask_prob)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, amp):
                reconstruction = model(masked)
                squared = (reconstruction - xb).pow(2)
                loss = (squared * mask).sum() / mask.sum().clamp_min(1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            batch_rows = len(rows)
            total_loss += float(loss.detach().item()) * batch_rows
            total_rows += batch_rows
            if step % args.log_every == 0 or step == steps:
                LOGGER.info(
                    "PROGRESS [fold %d][pretrain] epoch %d/%d batch %d/%d | recon=%.6f | lr=%.6f | %.1fs",
                    fold_index,
                    epoch + 1,
                    args.pretrain_epochs,
                    step,
                    steps,
                    total_loss / max(1, total_rows),
                    lr,
                    time.perf_counter() - epoch_started,
                )
        record = {
            "epoch": epoch,
            "loss": total_loss / max(1, total_rows),
            "lr": lr,
            "seconds": time.perf_counter() - epoch_started,
        }
        history.append(record)
        LOGGER.info(
            "EPOCH [fold %d][pretrain] %d/%d | recon=%.6f | lr=%.6f | %.1fs",
            fold_index,
            epoch + 1,
            args.pretrain_epochs,
            record["loss"],
            lr,
            record["seconds"],
        )
        save_torch_checkpoint(
            last_path,
            {
                "fingerprint": fingerprint,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "history": history,
                **capture_rng_state(),
            },
        )
    encoder_state = {key: value.detach().cpu().clone() for key, value in model.encoder.state_dict().items()}
    del model, optimizer, scaler
    gc.collect()
    return encoder_state


@torch.no_grad()
def evaluate_classifier(model, spec, tab, y, criterion, device, batch_size, amp):
    model.eval()
    losses = []
    probabilities = []
    for start in range(0, len(spec), batch_size):
        xb = spec[start : start + batch_size].to(device, non_blocking=True)
        tb = tab[start : start + batch_size].to(device, non_blocking=True)
        yb = y[start : start + batch_size].to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model(xb, tb)
            loss = criterion(logits, yb)
        losses.append(float(loss.detach().item()) * len(xb))
        probabilities.append(F.softmax(logits.detach().float(), dim=1).cpu().numpy())
    probs = _normalise_probabilities(np.concatenate(probabilities))
    truth = y.numpy()
    pred = probs.argmax(axis=1)
    return {
        "loss": float(np.sum(losses) / len(spec)),
        "macro_f1": float(
            f1_score(truth, pred, labels=np.arange(probs.shape[1]), average="macro", zero_division=0)
        ),
        "probabilities": probs,
    }


@torch.no_grad()
def predict_classifier(model, spec, tab, device, batch_size, amp):
    model.eval()
    probabilities = []
    for start in range(0, len(spec), batch_size):
        xb = spec[start : start + batch_size].to(device, non_blocking=True)
        tb = tab[start : start + batch_size].to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model(xb, tb)
        probabilities.append(F.softmax(logits.detach().float(), dim=1).cpu().numpy())
    return _normalise_probabilities(np.concatenate(probabilities))


def train_classifier(
    *,
    spec: torch.Tensor,
    tab: torch.Tensor,
    y_all: torch.Tensor,
    outer_train: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    amp: bool,
    fold_index: int,
    fold_dir: Path,
    fingerprint: str,
    initial_encoder_state: dict[str, torch.Tensor],
    epochs: int,
    patience: int,
    stage: str = "train",
) -> dict[str, Any]:
    model = SpectrumClassifier(
        spec.shape[1],
        tab.shape[1],
        len(torch.unique(y_all)),
        args.base_channels,
        args.embedding_dim,
        args.dropout,
    ).to(device)
    if initial_encoder_state:
        model.encoder.load_state_dict(initial_encoder_state)
    inner_train, inner_val = inner_split_indices(
        y_all[outer_train].numpy(),
        args.inner_holdout,
        args.seed,
        fold_index,
        len(torch.unique(y_all)),
    )
    inner_train_global = outer_train[inner_train]
    inner_val_global = outer_train[inner_val]
    x_train, t_train, y_train = spec[inner_train_global], tab[inner_train_global], y_all[inner_train_global]
    x_val, t_val, y_val = spec[inner_val_global], tab[inner_val_global], y_all[inner_val_global]
    weights = class_weight_array(y_train.numpy(), len(torch.unique(y_all)), args.class_weight_power)
    weight_tensor = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = make_scaler(amp)
    last_path = fold_dir / f"{stage}_last.pt"
    best_path = fold_dir / f"{stage}_best.pt"
    start_epoch = 0
    best_score = float("-inf")
    best_epoch = 0
    history = []
    if last_path.exists():
        checkpoint = load_torch_checkpoint(last_path, map_location=device)
        if checkpoint.get("fingerprint") != fingerprint:
            raise RuntimeError(f"Classifier checkpoint mismatch: {last_path}; use --fresh")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        restore_rng_state(checkpoint)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        history = list(checkpoint.get("history", []))
        LOGGER.info("[fold %d][%s] resume at epoch %d", fold_index, stage, start_epoch + 1)

    for epoch in range(start_epoch, epochs):
        epoch_started = time.perf_counter()
        lr = lr_at_epoch(epoch, epochs, args.lr, args.warmup_epochs, 0.03)
        set_optimizer_lr(optimizer, lr)
        model.train()
        order = torch.randperm(len(x_train))
        total_loss = 0.0
        total_correct = 0
        total_rows = 0
        steps = math.ceil(len(x_train) / args.batch_size)
        for step, start in enumerate(range(0, len(x_train), args.batch_size), start=1):
            rows = order[start : start + args.batch_size]
            xb = x_train[rows].to(device, non_blocking=True)
            tb = t_train[rows].to(device, non_blocking=True)
            yb = y_train[rows].to(device, non_blocking=True)
            xb = augment_classifier_batch(xb)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, amp):
                logits = model(xb, tb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            batch_rows = len(rows)
            total_loss += float(loss.detach().item()) * batch_rows
            total_correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
            total_rows += batch_rows
            if step % args.log_every == 0 or step == steps:
                LOGGER.info(
                    "PROGRESS [fold %d][%s] epoch %d/%d batch %d/%d | loss=%.5f | acc=%.5f | lr=%.6f | %.1fs",
                    fold_index,
                    stage,
                    epoch + 1,
                    epochs,
                    step,
                    steps,
                    total_loss / max(1, total_rows),
                    total_correct / max(1, total_rows),
                    lr,
                    time.perf_counter() - epoch_started,
                )
        validation = evaluate_classifier(
            model, x_val, t_val, y_val, criterion, device, args.batch_size, amp
        )
        score = float(validation["macro_f1"])
        if score > best_score + 1e-8:
            best_score = score
            best_epoch = epoch
            save_torch_checkpoint(
                best_path,
                {
                    "fingerprint": fingerprint,
                    "epoch": epoch,
                    "best_score": best_score,
                    "model_state": model.state_dict(),
                    "inner_rows": inner_train_global.tolist(),
                    "inner_val_rows": inner_val_global.tolist(),
                },
            )
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, total_rows),
            "train_accuracy": total_correct / max(1, total_rows),
            "inner_loss": validation["loss"],
            "inner_macro_f1": score,
            "lr": lr,
            "seconds": time.perf_counter() - epoch_started,
        }
        history.append(record)
        LOGGER.info(
            "EPOCH [fold %d][%s] %d/%d | train_loss=%.5f | inner_loss=%.5f | inner_F1=%.5f | best=%.5f@%d | lr=%.6f | %.1fs",
            fold_index,
            stage,
            epoch + 1,
            epochs,
            record["train_loss"],
            record["inner_loss"],
            score,
            best_score,
            best_epoch + 1,
            lr,
            record["seconds"],
        )
        save_torch_checkpoint(
            last_path,
            {
                "fingerprint": fingerprint,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "history": history,
                **capture_rng_state(),
            },
        )
        if epoch - best_epoch >= patience:
            LOGGER.info("[fold %d][%s] early stop after epoch %d", fold_index, stage, epoch + 1)
            break

    result = {
        "best_epoch": int(best_epoch),
        "best_inner_macro_f1": float(best_score),
        "epochs_ran": int(history[-1]["epoch"] + 1 if history else start_epoch),
        "history": history,
        "best_path": str(best_path),
        "inner_train_rows": int(len(inner_train_global)),
        "inner_val_rows": int(len(inner_val_global)),
    }
    del model, optimizer, scaler
    gc.collect()
    return result


def load_best_classifier(
    best_path: Path,
    spec: torch.Tensor,
    tab: torch.Tensor,
    class_count: int,
    args: argparse.Namespace,
    device: torch.device,
) -> SpectrumClassifier:
    checkpoint = load_torch_checkpoint(best_path, map_location=device)
    model = SpectrumClassifier(
        spec.shape[1], tab.shape[1], class_count, args.base_channels, args.embedding_dim, args.dropout
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model


def stratified_rows(y: np.ndarray, max_rows: int) -> np.ndarray:
    return stratified_subset_indices(y, max_rows=max_rows, seed=0)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    if args.smoke:
        args.max_rows = args.max_rows or 600
        args.folds = min(args.folds, 2)
        args.pretrain_epochs = min(args.pretrain_epochs, 1)
        args.epochs = min(args.epochs, 2)
        args.patience = min(args.patience, 1)
        args.permutation_epochs = min(args.permutation_epochs, 1)
        args.batch_size = min(args.batch_size, 64)
        args.base_channels = min(args.base_channels, 8)
        args.embedding_dim = min(args.embedding_dim, 32)
        args.log_every = min(args.log_every, 5)
    if args.no_pretrain:
        args.pretrain_epochs = 0
    run_dir = Path(args.run_dir)
    if args.fresh and run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "cache").mkdir(parents=True, exist_ok=True)
    (run_dir / "folds").mkdir(exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)

    torch.set_num_threads(max(1, args.threads))
    device = resolve_device(args.device)
    amp = bool(not args.no_amp and device.type == "cuda")
    set_global_seeds(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    LOGGER.info("device=%s | amp=%s | smoke=%s", device, amp, args.smoke)

    competition = load_competition_config(DEFAULT_CONFIG)
    train_meta, test_meta, bearings, sample = load_tables(competition)
    train_signals = np.load(competition.train_signal_path, mmap_mode="r")
    test_signals = np.load(competition.test_signal_path, mmap_mode="r")
    y = train_meta[competition.target_column].map(
        {label: index for index, label in enumerate(competition.class_labels)}
    ).to_numpy(dtype=np.int64)
    if args.max_rows is not None and args.max_rows < len(y):
        subset = stratified_rows(y, args.max_rows)
        train_meta = train_meta.iloc[subset].reset_index(drop=True)
        train_signals = np.asarray(train_signals[subset])
        y = y[subset]
    class_labels = list(competition.class_labels)
    class_count = len(class_labels)
    folds, assignment = build_splits(y, args.folds, competition.seed)
    alignment = None
    reference_path = REPO_ROOT / "artifacts/factory_doctor/run_cnn/splits.npz"
    if reference_path.exists() and len(y) == 20000 and args.folds == 5:
        reference = np.load(reference_path)["fold_assignment"]
        alignment = float((reference == assignment).mean())
        if alignment < 1.0:
            raise RuntimeError(f"Spectrum folds do not match run_cnn: {alignment}")
        LOGGER.info("fold alignment vs run_cnn: 100%")
    np.savez(run_dir / "splits.npz", fold_assignment=assignment)

    spectrum_config = OrderSpectrumConfig()
    cache_train = run_dir / "cache" / "spectrum_train.npy"
    cache_test = run_dir / "cache" / "spectrum_test.npy"
    if cache_train.exists() and cache_test.exists():
        spectrum_train = np.load(cache_train)
        spectrum_test = np.load(cache_test)
        if spectrum_train.shape[0] != len(y) or spectrum_test.shape[0] != len(test_meta):
            raise RuntimeError("Feature cache row count mismatch; use --fresh")
        LOGGER.info("loaded cached spectra %s / %s", spectrum_train.shape, spectrum_test.shape)
    else:
        started = time.perf_counter()
        spectrum_train = build_order_spectrum(train_signals, train_meta, spectrum_config)
        LOGGER.info("train spectra %s in %.1fs", spectrum_train.shape, time.perf_counter() - started)
        started = time.perf_counter()
        spectrum_test = build_order_spectrum(test_signals, test_meta, spectrum_config)
        LOGGER.info("test spectra %s in %.1fs", spectrum_test.shape, time.perf_counter() - started)
        atomic_save_npy(cache_train, spectrum_train)
        atomic_save_npy(cache_test, spectrum_test)

    train_numeric = raw_numeric_features(train_meta, bearings)
    test_numeric = raw_numeric_features(test_meta, bearings)
    spec_tensor = torch.from_numpy(spectrum_train)
    test_spec_tensor = torch.from_numpy(spectrum_test)
    y_tensor = torch.from_numpy(y)
    rms = np.sqrt(np.mean(np.asarray(train_signals, dtype=np.float32) ** 2, axis=1))
    fingerprint = sha256_text(
        json.dumps(
            {
                "rows": len(y),
                "folds": args.folds,
                "seed": args.seed,
                "shape": list(spectrum_train.shape),
                "channels": spectrum_config.channel_names,
                "pretrain_epochs": args.pretrain_epochs,
                "epochs": args.epochs,
                "base_channels": args.base_channels,
                "embedding_dim": args.embedding_dim,
                "dropout": args.dropout,
                "lr": args.lr,
                "pretrain_lr": args.pretrain_lr,
                "weight_decay": args.weight_decay,
                "label_smoothing": args.label_smoothing,
                "class_weight_power": args.class_weight_power,
                "inner_holdout": args.inner_holdout,
            },
            sort_keys=True,
        )
    )

    dummy = dummy_oof_baseline(y, folds, class_count, class_labels)
    LOGGER.info("DUMMY fold-prior macro-F1=%.5f", dummy["macro_f1"])

    # Shuffled-target hard gate on fold 0.  No pretrained weights are used.
    permutation_dir = run_dir / "permutation"
    permutation_dir.mkdir(exist_ok=True)
    outer_train, outer_val = folds[0]
    tab_train_np, _, _ = fold_tabular_features(
        train_meta, test_meta, train_numeric, test_numeric, outer_train
    )
    tab_tensor = torch.from_numpy(tab_train_np)
    rng = np.random.default_rng(args.seed + 9001)
    shuffled_y = y.copy()
    rng.shuffle(shuffled_y)
    shuffled_tensor = torch.from_numpy(shuffled_y)
    permutation_train = train_classifier(
        spec=spec_tensor,
        tab=tab_tensor,
        y_all=shuffled_tensor,
        outer_train=outer_train,
        args=args,
        device=device,
        amp=amp,
        fold_index=0,
        fold_dir=permutation_dir,
        fingerprint=fingerprint + ":permutation",
        initial_encoder_state={},
        epochs=args.permutation_epochs,
        patience=args.permutation_epochs,
        stage="permutation",
    )
    permutation_model = load_best_classifier(
        Path(permutation_train["best_path"]), spec_tensor, tab_tensor, class_count, args, device
    )
    permutation_tab = torch.from_numpy(tab_train_np[outer_val])
    permutation_probs = predict_classifier(
        permutation_model,
        spec_tensor[outer_val],
        permutation_tab,
        device,
        args.batch_size,
        amp,
    )
    permutation_score = float(
        f1_score(y[outer_val], permutation_probs.argmax(axis=1), labels=np.arange(class_count), average="macro")
    )
    permutation_threshold = max(0.35, float(dummy["macro_f1"]) + 0.12)
    LOGGER.info(
        "PERMUTATION shuffled-target macro-F1=%.5f | hard threshold=%.5f",
        permutation_score,
        permutation_threshold,
    )
    if permutation_score > permutation_threshold:
        raise RuntimeError("Permutation gate failed; investigate leakage before training")
    del permutation_model, tab_tensor, permutation_tab
    gc.collect()

    oof = np.zeros((len(y), class_count), dtype=np.float64)
    test_probabilities = []
    fold_reports = {}
    for fold_index, (outer_train, outer_val) in enumerate(folds):
        fold_dir = run_dir / "folds" / f"fold_{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        oof_path = fold_dir / "val_probs.npy"
        test_path = fold_dir / "test_probs.npy"
        report_path = fold_dir / "report.json"
        if oof_path.exists() and test_path.exists() and report_path.exists():
            saved = np.load(oof_path)
            if saved.shape != (len(outer_val), class_count):
                raise RuntimeError(f"Fold {fold_index} checkpoint shape mismatch; use --fresh")
            oof[outer_val] = saved
            test_probabilities.append(np.load(test_path))
            fold_reports[str(fold_index)] = json.loads(report_path.read_text(encoding="utf-8"))
            LOGGER.info("[fold %d] resumed completed predictions", fold_index)
            continue

        fold_started = time.perf_counter()
        set_global_seeds(args.seed + 101 * fold_index)
        tab_train_np, tab_test_np, tabular_fit = fold_tabular_features(
            train_meta, test_meta, train_numeric, test_numeric, outer_train
        )
        tab_tensor = torch.from_numpy(tab_train_np)
        test_tab_tensor = torch.from_numpy(tab_test_np)
        encoder_state = pretrain_encoder(
            spec=spec_tensor,
            outer_train=outer_train,
            args=args,
            device=device,
            amp=amp,
            fold_index=fold_index,
            fold_dir=fold_dir,
            fingerprint=fingerprint,
        )
        training = train_classifier(
            spec=spec_tensor,
            tab=tab_tensor,
            y_all=y_tensor,
            outer_train=outer_train,
            args=args,
            device=device,
            amp=amp,
            fold_index=fold_index,
            fold_dir=fold_dir,
            fingerprint=fingerprint,
            initial_encoder_state=encoder_state,
            epochs=args.epochs,
            patience=args.patience,
        )
        model = load_best_classifier(
            Path(training["best_path"]), spec_tensor, tab_tensor, class_count, args, device
        )
        val_probs = predict_classifier(
            model, spec_tensor[outer_val], tab_tensor[outer_val], device, args.batch_size, amp
        )
        test_probs = predict_classifier(
            model, test_spec_tensor, test_tab_tensor, device, args.batch_size, amp
        )
        oof[outer_val] = val_probs
        test_probabilities.append(test_probs)
        fold_score = float(
            f1_score(y[outer_val], val_probs.argmax(axis=1), labels=np.arange(class_count), average="macro")
        )
        report = {
            **training,
            "outer_oof_macro_f1": fold_score,
            "seconds": time.perf_counter() - fold_started,
            "tabular_fit": tabular_fit,
            "pretrain_rows": int(len(outer_train)),
            "test_used_for_fitting": False,
        }
        atomic_save_npy(oof_path, val_probs)
        atomic_save_npy(test_path, test_probs)
        atomic_write_json(report_path, report)
        fold_reports[str(fold_index)] = report
        LOGGER.info(
            "[fold %d] outer OOF macro-F1=%.5f | best inner=%.5f | elapsed=%s",
            fold_index,
            fold_score,
            training["best_inner_macro_f1"],
            format_seconds(report["seconds"]),
        )
        del model, tab_tensor, test_tab_tensor, encoder_state
        gc.collect()

    test_probability = _normalise_probabilities(np.mean(np.stack(test_probabilities), axis=0))
    untuned = compute_metrics(y, oof, class_labels, include_confusion=True)
    nested = nested_bias_evaluation(oof, y, assignment, class_labels, recall_floor=0.0)
    final_tuning = tune_class_bias(oof, y, class_count, recall_floor=0.0)
    improvement = float(nested["metrics"]["macro_f1"] - untuned["macro_f1"])
    strategy = "tuned" if improvement > 1e-5 else "untuned"
    bias = np.asarray(final_tuning["bias"]) if strategy == "tuned" else np.zeros(class_count)
    honest_predictions = np.asarray(nested["predictions"]) if strategy == "tuned" else oof.argmax(axis=1)
    honest_metrics = dict(nested["metrics"] if strategy == "tuned" else untuned)
    honest_metrics["bootstrap_macro_f1"] = bootstrap_macro_f1_ci(y, honest_predictions, seed=42, iterations=2000)
    if not args.smoke and honest_metrics["macro_f1"] < dummy["macro_f1"] + 0.05:
        raise RuntimeError("Model does not clear the dummy hard gate")
    if args.smoke and honest_metrics["macro_f1"] < dummy["macro_f1"] + 0.05:
        LOGGER.warning("Smoke run is deliberately undertrained; skipping the dummy improvement gate")

    quartile_error = {}
    for class_index, label in enumerate(class_labels):
        mask = y == class_index
        quartiles = pd.qcut(rms[mask], 4, labels=False, duplicates="drop")
        errors = (honest_predictions[mask] != class_index).astype(float)
        quartile_error[label] = [
            float(errors[quartiles == q].mean()) if (quartiles == q).any() else None for q in range(4)
        ]

    test_predictions = apply_class_bias(test_probability, bias) if strategy == "tuned" else test_probability.argmax(axis=1)
    submission = sample.copy()
    labels_array = np.asarray(class_labels, dtype=object)
    id_to_label = dict(zip(test_meta[competition.id_column].astype(str), labels_array[test_predictions]))
    submission["label"] = submission[competition.submission_id_column].astype(str).map(id_to_label)
    if submission["label"].isna().any() or len(submission) != 10000:
        raise RuntimeError("Submission validation failed")
    submission_path = run_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    atomic_save_npy(run_dir / "oof_probs.npy", oof)
    atomic_save_npy(run_dir / "test_probs.npy", test_probability)

    summary = {
        "created_at": utc_now(),
        "settings": vars(args),
        "device": str(device),
        "spectrum": {
            "shape": list(spectrum_train.shape),
            "channels": list(spectrum_config.channel_names),
            "per_row_transform_only": True,
            "pretraining": "masked-spectrum reconstruction, outer-training rows only",
        },
        "fold_alignment_vs_run_prod_v2": alignment,
        "dummy": dummy,
        "permutation": {"macro_f1": permutation_score, "threshold": permutation_threshold, "passed": True},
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
    atomic_write_json(run_dir / "summary.json", summary)

    print("\n" + "=" * 72)
    print(
        f"SPECTRUM OOF macro-F1={honest_metrics['macro_f1']:.5f} | "
        f"untuned={untuned['macro_f1']:.5f} | strategy={strategy}"
    )
    ci = honest_metrics["bootstrap_macro_f1"]
    print(f"CI95=[{ci['lower_95']:.5f}, {ci['upper_95']:.5f}] | dummy={dummy['macro_f1']:.5f} | permutation={permutation_score:.5f}")
    for label in class_labels:
        row = honest_metrics["per_class"][label]
        print(f"  {label:<15} recall={row['recall']:.4f} precision={row['precision']:.4f} f1={row['f1']:.4f} FN={row['false_negative']}")
    print("quiet-quartile error (Q0 quietest -> Q3 loudest):")
    for label, values in quartile_error.items():
        print(f"  {label:<15} " + "  ".join("n/a" if value is None else f"{value:.3f}" for value in values))
    print(f"submission: {submission_path} | sha256={summary['submission']['sha256']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
