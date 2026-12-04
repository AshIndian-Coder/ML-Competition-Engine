#!/usr/bin/env python
"""Multi-task order-spectrum Transformer for Factory Doctor.

Advanced training pipeline aimed at the measured bottleneck: ultra-quiet
faults called healthy.  On top of the RPM-synchronous spectra it combines:

* masked-autoencoder pretraining (outer-training rows only);
* focal cross-entropy with class weights + label smoothing (1% label noise);
* auxiliary SEVERITY regression against healthy-referenced residual targets
  (1X amplitude, 2X amplitude, bearing envelope BPFO amplitude) so the encoder
  must measure weak-fault strength, not only vote on classes;
* supervised contrastive loss on the CLS embedding;
* curriculum weighting (loud, easy examples emphasized early);
* EMA weights, cosine LR, test-time augmentation;
* inner-holdout early stopping, per-epoch checkpoints, fold resume,
  DummyClassifier and shuffled-target hard gates.

OOF/test probabilities are fold-aligned for stack_factory_doctor_models.py.

Smoke:
    .venv\\Scripts\\python.exe scripts\\train_factory_doctor_multitask.py --smoke --fresh --device cpu --run-dir artifacts\\factory_doctor\\smoke_multitask

Full:
    .venv\\Scripts\\python.exe scripts\\train_factory_doctor_multitask.py --run-dir artifacts\\factory_doctor\\run_multitask --device gpu --fresh
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from ml_engine.features.factory_doctor_residual import HealthyResidualizer  # noqa: E402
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
from train_factory_doctor_spectrum import (  # noqa: E402
    fold_tabular_features,
    make_scaler,
    autocast,
    random_span_mask,
    raw_numeric_features,
    resolve_device,
)

LOGGER = logging.getLogger("factory_doctor.multitask")
AUX_COLUMNS = ("res_v3_order_1_log_amp", "res_v3_order_2_log_amp", "res_v3_env_max_bpfo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="artifacts/factory_doctor/run_multitask")
    p.add_argument("--device", choices=("cpu", "gpu", "auto"), default="auto")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--pretrain-epochs", type=int, default=15)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--permutation-epochs", type=int, default=3)
    p.add_argument("--inner-holdout", type=float, default=0.10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--pretrain-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument("--focal-gamma", type=float, default=1.0)
    p.add_argument("--class-weight-power", type=float, default=0.25)
    p.add_argument("--aux-weight", type=float, default=0.2)
    p.add_argument("--supcon-weight", type=float, default=0.05)
    p.add_argument("--supcon-temp", type=float, default=0.1)
    p.add_argument("--curriculum-frac", type=float, default=0.3)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--mask-prob", type=float, default=0.75)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-pretrain", action="store_true")
    p.add_argument("--no-tta", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SpectrumTransformer(nn.Module):
    def __init__(self, in_channels: int, points: int, d_model: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
            nn.Conv1d(64, d_model, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(inplace=True),
        )
        self.stem.eval()  # do not touch BN running stats during shape probing
        with torch.no_grad():
            tokens = self.stem(torch.zeros(1, in_channels, points)).shape[-1]
        self.stem.train()
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, tokens + 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        tokens = self.stem(x).transpose(1, 2)  # (B, tokens, d)
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos
        encoded = self.encoder(tokens)
        return self.norm(encoded[:, 0])


class PretrainDecoder(nn.Module):
    def __init__(self, encoder: SpectrumTransformer, in_channels: int, points: int, d_model: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Sequential(
            nn.Linear(d_model, 512), nn.SiLU(inplace=True), nn.Linear(512, in_channels * points)
        )
        self.shape = (in_channels, points)

    def forward(self, x):
        return self.decoder(self.encoder(x)).reshape(-1, *self.shape)


class MultiTaskClassifier(nn.Module):
    def __init__(self, encoder: SpectrumTransformer, tabular_dim: int, d_model: int, class_count: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.tabular = nn.Sequential(
            nn.Linear(tabular_dim, 64), nn.SiLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, 32), nn.SiLU(inplace=True)
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model + 32, 128), nn.SiLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, class_count)
        )
        self.severity = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(inplace=True), nn.Linear(64, len(AUX_COLUMNS)))

    def forward(self, spectrum, tabular):
        embedding = self.encoder(spectrum)
        logits = self.classifier(torch.cat([embedding, self.tabular(tabular)], dim=1))
        severity = self.severity(embedding)
        return logits, severity, embedding


# ---------------------------------------------------------------------------
# Losses and helpers
# ---------------------------------------------------------------------------
def focal_per_sample(logits, targets, gamma: float, weight, smoothing: float):
    ce = F.cross_entropy(logits, targets, weight=weight, label_smoothing=smoothing, reduction="none")
    pt = F.softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1).clamp_min(1e-6)
    return ((1.0 - pt) ** gamma) * ce


def supervised_contrastive(embedding, targets, temperature: float):
    emb = F.normalize(embedding, dim=1)
    sim = emb @ emb.T / temperature
    batch = emb.shape[0]
    self_mask = torch.eye(batch, dtype=torch.bool, device=emb.device)
    sim = sim.masked_fill(self_mask, -1e4)
    positives = (targets.unsqueeze(0) == targets.unsqueeze(1)) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    counts = positives.sum(dim=1)
    valid = counts > 0
    if not valid.any():
        return embedding.sum() * 0.0
    mean_log_prob = (log_prob * positives.float()).sum(dim=1)[valid] / counts[valid].float()
    return -mean_log_prob.mean()


def ema_update(ema_model, model, decay: float):
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)
        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def tta_views(x):
    views = [x, x + 0.01 * torch.randn_like(x), torch.roll(x, 2, dims=-1), torch.roll(x, -2, dims=-1)]
    masked, _ = random_span_mask(x, probability=1.0, max_width=16)
    views.append(masked)
    return views


@torch.no_grad()
def predict_probs(model, spec, tab, device, batch_size, amp, use_tta: bool):
    model.eval()
    outputs = []
    for start in range(0, len(spec), batch_size):
        xb = spec[start : start + batch_size].to(device, non_blocking=True)
        tb = tab[start : start + batch_size].to(device, non_blocking=True)
        views = tta_views(xb) if use_tta else [xb]
        probs = None
        for view in views:
            with autocast(device, amp):
                logits, _, _ = model(view, tb)
            current = F.softmax(logits.detach().float(), dim=1)
            probs = current if probs is None else probs + current
        outputs.append((probs / len(views)).cpu().numpy())
    return _normalise_probabilities(np.concatenate(outputs))


@torch.no_grad()
def evaluate(model, spec, tab, y, device, batch_size, amp, class_count):
    probs = predict_probs(model, spec, tab, device, batch_size, amp, use_tta=False)
    pred = probs.argmax(axis=1)
    return float(f1_score(y.numpy(), pred, labels=np.arange(class_count), average="macro", zero_division=0))


def pretrain(spec, outer_train, args, device, amp, fold_index, fold_dir, fingerprint):
    if args.no_pretrain or args.pretrain_epochs <= 0:
        return None
    encoder = SpectrumTransformer(spec.shape[1], spec.shape[2], args.d_model, args.layers, args.heads, args.dropout)
    model = PretrainDecoder(encoder, spec.shape[1], spec.shape[2], args.d_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=args.weight_decay)
    scaler = make_scaler(amp)
    path = fold_dir / "pretrain_last.pt"
    start_epoch = 0
    if path.exists():
        ckpt = load_torch_checkpoint(path, map_location=device)
        if ckpt.get("fingerprint") != fingerprint:
            raise RuntimeError("Pretrain checkpoint mismatch; use --fresh")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scaler_state"):
            scaler.load_state_dict(ckpt["scaler_state"])
        restore_rng_state(ckpt)
        start_epoch = int(ckpt["epoch"]) + 1
    for epoch in range(start_epoch, args.pretrain_epochs):
        started = time.perf_counter()
        lr = lr_at_epoch(epoch, args.pretrain_epochs, args.pretrain_lr, 1.0, 0.05)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        order = torch.randperm(len(outer_train))
        total_loss, total_rows = 0.0, 0
        steps = math.ceil(len(outer_train) / args.batch_size)
        for step, start in enumerate(range(0, len(outer_train), args.batch_size), start=1):
            rows = outer_train[order[start : start + args.batch_size].numpy()]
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
            total_loss += float(loss.detach().item()) * len(rows)
            total_rows += len(rows)
            if step % args.log_every == 0 or step == steps:
                LOGGER.info(
                    "PROGRESS [fold %d][pretrain] epoch %d/%d batch %d/%d | recon=%.5f | lr=%.6f | %.1fs",
                    fold_index, epoch + 1, args.pretrain_epochs, step, steps,
                    total_loss / max(1, total_rows), lr, time.perf_counter() - started,
                )
        LOGGER.info(
            "EPOCH [fold %d][pretrain] %d/%d | recon=%.5f | %.1fs",
            fold_index, epoch + 1, args.pretrain_epochs, total_loss / max(1, total_rows), time.perf_counter() - started,
        )
        save_torch_checkpoint(path, {
            "fingerprint": fingerprint, "epoch": epoch, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(), **capture_rng_state(),
        })
    state = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    del model, optimizer, scaler
    gc.collect()
    return state


def train_fold(spec, tab, aux, rms_rank, y_all, outer_train, args, device, amp, fold_index, fold_dir,
               fingerprint, encoder_state, class_count, stage="train", epochs=None, patience=None):
    epochs = epochs or args.epochs
    patience = patience if patience is not None else args.patience
    encoder = SpectrumTransformer(spec.shape[1], spec.shape[2], args.d_model, args.layers, args.heads, args.dropout)
    model = MultiTaskClassifier(encoder, tab.shape[1], args.d_model, class_count, args.dropout).to(device)
    if encoder_state is not None:
        model.encoder.load_state_dict(encoder_state)
    ema = MultiTaskClassifier(
        SpectrumTransformer(spec.shape[1], spec.shape[2], args.d_model, args.layers, args.heads, args.dropout),
        tab.shape[1], args.d_model, class_count, args.dropout,
    ).to(device)
    ema.load_state_dict(model.state_dict())
    for param in ema.parameters():
        param.requires_grad_(False)

    inner_train, inner_val = inner_split_indices(
        y_all[outer_train].numpy(), args.inner_holdout, args.seed, fold_index, class_count
    )
    tr_rows = outer_train[inner_train]
    va_rows = outer_train[inner_val]
    x_train, t_train = spec[tr_rows], tab[tr_rows]
    a_train, r_train, y_train = aux[tr_rows], rms_rank[tr_rows], y_all[tr_rows]
    weights = class_weight_array(y_train.numpy(), class_count, args.class_weight_power)
    weight_tensor = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = make_scaler(amp)
    last_path, best_path = fold_dir / f"{stage}_last.pt", fold_dir / f"{stage}_best.pt"
    start_epoch, best_score, best_epoch = 0, float("-inf"), 0
    if last_path.exists():
        ckpt = load_torch_checkpoint(last_path, map_location=device)
        if ckpt.get("fingerprint") != fingerprint:
            raise RuntimeError(f"{stage} checkpoint mismatch; use --fresh")
        model.load_state_dict(ckpt["model_state"])
        ema.load_state_dict(ckpt["ema_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scaler_state"):
            scaler.load_state_dict(ckpt["scaler_state"])
        restore_rng_state(ckpt)
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt["best_score"])
        best_epoch = int(ckpt["best_epoch"])
        LOGGER.info("[fold %d][%s] resume at epoch %d", fold_index, stage, start_epoch + 1)

    for epoch in range(start_epoch, epochs):
        started = time.perf_counter()
        lr = lr_at_epoch(epoch, epochs, args.lr, args.warmup_epochs, 0.03)
        for group in optimizer.param_groups:
            group["lr"] = lr
        curriculum = max(0.0, 1.0 - epoch / max(1.0, args.curriculum_frac * epochs))
        model.train()
        order = torch.randperm(len(x_train))
        total_loss = total_ce = total_correct = total_rows = 0
        steps = math.ceil(len(x_train) / args.batch_size)
        for step, start in enumerate(range(0, len(x_train), args.batch_size), start=1):
            rows = order[start : start + args.batch_size]
            xb = x_train[rows].to(device, non_blocking=True)
            tb = t_train[rows].to(device, non_blocking=True)
            ab = a_train[rows].to(device, non_blocking=True)
            yb = y_train[rows].to(device, non_blocking=True)
            rb = r_train[rows].to(device, non_blocking=True)
            if torch.rand((), device=device) < 0.5:
                xb = xb + 0.01 * torch.randn_like(xb)
            sample_weight = (1.0 + curriculum * (2.0 * rb - 1.0)).clamp(0.5, 2.0)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, amp):
                logits, severity, embedding = model(xb, tb)
                ce_per_sample = focal_per_sample(logits, yb, args.focal_gamma, weight_tensor, args.label_smoothing)
                ce = (ce_per_sample * sample_weight).mean()
                aux_loss = F.mse_loss(severity.float(), ab.float())
                supcon = supervised_contrastive(embedding.float(), yb, args.supcon_temp)
                loss = ce + args.aux_weight * aux_loss + args.supcon_weight * supcon
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema_update(ema, model, args.ema_decay)
            total_loss += float(loss.detach().item()) * len(rows)
            total_ce += float(ce.detach().item()) * len(rows)
            total_correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
            total_rows += len(rows)
            if step % args.log_every == 0 or step == steps:
                LOGGER.info(
                    "PROGRESS [fold %d][%s] epoch %d/%d batch %d/%d | loss=%.5f | ce=%.5f | acc=%.5f | lr=%.6f | %.1fs",
                    fold_index, stage, epoch + 1, epochs, step, steps,
                    total_loss / max(1, total_rows), total_ce / max(1, total_rows),
                    total_correct / max(1, total_rows), lr, time.perf_counter() - started,
                )
        score = evaluate(ema, spec[va_rows], tab[va_rows], y_all[va_rows], device, args.batch_size, amp, class_count)
        if score > best_score + 1e-8:
            best_score, best_epoch = score, epoch
            save_torch_checkpoint(best_path, {
                "fingerprint": fingerprint, "epoch": epoch, "best_score": best_score,
                "model_state": model.state_dict(), "ema_state": ema.state_dict(),
            })
        LOGGER.info(
            "EPOCH [fold %d][%s] %d/%d | loss=%.5f | inner_F1(EMA)=%.5f | best=%.5f@%d | lr=%.6f | %.1fs",
            fold_index, stage, epoch + 1, epochs, total_loss / max(1, total_rows),
            score, best_score, best_epoch + 1, lr, time.perf_counter() - started,
        )
        save_torch_checkpoint(last_path, {
            "fingerprint": fingerprint, "epoch": epoch, "model_state": model.state_dict(),
            "ema_state": ema.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(), "best_score": best_score, "best_epoch": best_epoch,
            **capture_rng_state(),
        })
        if epoch - best_epoch >= patience:
            LOGGER.info("[fold %d][%s] early stop after epoch %d", fold_index, stage, epoch + 1)
            break
    result = {"best_epoch": int(best_epoch), "best_inner_macro_f1": float(best_score), "best_path": str(best_path)}
    del model, ema, optimizer, scaler
    gc.collect()
    return result


def load_ema_model(best_path, spec, tab_dim, args, device, class_count):
    encoder = SpectrumTransformer(spec.shape[1], spec.shape[2], args.d_model, args.layers, args.heads, args.dropout)
    model = MultiTaskClassifier(encoder, tab_dim, args.d_model, class_count, args.dropout).to(device)
    ckpt = load_torch_checkpoint(best_path, map_location=device)
    model.load_state_dict(ckpt["ema_state"])
    return model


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
        args.d_model = min(args.d_model, 32)
        args.layers = min(args.layers, 1)
        args.heads = min(args.heads, 2)
        args.log_every = min(args.log_every, 5)
    if args.no_pretrain:
        args.pretrain_epochs = 0
    run_dir = Path(args.run_dir)
    if args.fresh and run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "folds").mkdir(parents=True, exist_ok=True)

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
    y = train_meta[competition.target_column].map(
        {label: index for index, label in enumerate(competition.class_labels)}
    ).to_numpy(dtype=np.int64)
    subset = None
    if args.max_rows is not None and args.max_rows < len(y):
        subset = stratified_subset_indices(y, max_rows=args.max_rows, seed=0)
        train_meta = train_meta.iloc[subset].reset_index(drop=True)
        y = y[subset]
    class_labels = list(competition.class_labels)
    class_count = len(class_labels)

    # Reuse the cached order spectra and the v2v3 feature cache.
    spectrum_train = np.load(REPO_ROOT / "artifacts/factory_doctor/run_spectrum/cache/spectrum_train.npy")
    spectrum_test = np.load(REPO_ROOT / "artifacts/factory_doctor/run_spectrum/cache/spectrum_test.npy")
    features_train = pd.read_parquet(REPO_ROOT / "artifacts/factory_doctor/run_refine/cache/features_train_v2v3.parquet")
    features_test = pd.read_parquet(REPO_ROOT / "artifacts/factory_doctor/run_refine/cache/features_test_v2v3.parquet")
    if subset is not None:
        spectrum_train = spectrum_train[subset]
        features_train = features_train.iloc[subset].reset_index(drop=True)
    rms = features_train["rms"].to_numpy()

    folds, assignment = build_splits(y, args.folds, competition.seed)
    reference_path = REPO_ROOT / "artifacts/factory_doctor/run_cnn/splits.npz"
    if reference_path.exists() and len(y) == 20000 and args.folds == 5:
        reference = np.load(reference_path)["fold_assignment"]
        if not np.array_equal(reference, assignment):
            raise RuntimeError("Multitask folds do not match run_cnn")
        LOGGER.info("fold alignment vs run_cnn: 100%")
    np.savez(run_dir / "splits.npz", fold_assignment=assignment)

    train_numeric = raw_numeric_features(train_meta, bearings)
    test_numeric = raw_numeric_features(test_meta, bearings)
    spec_tensor = torch.from_numpy(spectrum_train)
    test_spec_tensor = torch.from_numpy(spectrum_test)
    y_tensor = torch.from_numpy(y)
    fingerprint = sha256_text(json.dumps({
        "rows": len(y), "d_model": args.d_model, "layers": args.layers, "heads": args.heads,
        "pretrain": args.pretrain_epochs, "epochs": args.epochs, "lr": args.lr,
        "aux": args.aux_weight, "supcon": args.supcon_weight, "focal": args.focal_gamma,
    }, sort_keys=True))

    dummy = dummy_oof_baseline(y, folds, class_count, class_labels)
    LOGGER.info("DUMMY fold-prior macro-F1=%.5f", dummy["macro_f1"])

    # Permutation gate on fold 0 with shuffled targets (no pretrained weights).
    perm_dir = run_dir / "permutation"
    perm_dir.mkdir(exist_ok=True)
    outer_train, outer_val = folds[0]
    tab_train_np, _, _ = fold_tabular_features(train_meta, test_meta, train_numeric, test_numeric, outer_train)
    rng = np.random.default_rng(args.seed + 9001)
    shuffled_y = y.copy()
    rng.shuffle(shuffled_y)
    zero_aux = torch.zeros(len(y), len(AUX_COLUMNS))
    zero_rank = torch.full((len(y),), 0.5)
    train_fold(
        spec_tensor, torch.from_numpy(tab_train_np), zero_aux, zero_rank, torch.from_numpy(shuffled_y),
        outer_train, args, device, amp, 0, perm_dir, fingerprint + ":permutation",
        None, class_count, stage="permutation", epochs=args.permutation_epochs, patience=args.permutation_epochs,
    )
    perm_model = load_ema_model(Path(perm_dir / "permutation_best.pt"), spec_tensor, tab_train_np.shape[1], args, device, class_count)
    perm_probs = predict_probs(perm_model, spec_tensor[outer_val], torch.from_numpy(tab_train_np[outer_val]), device, args.batch_size, amp, False)
    permutation_score = float(f1_score(y[outer_val], perm_probs.argmax(axis=1), labels=np.arange(class_count), average="macro"))
    permutation_threshold = max(0.35, float(dummy["macro_f1"]) + 0.12)
    LOGGER.info("PERMUTATION macro-F1=%.5f | hard threshold=%.5f", permutation_score, permutation_threshold)
    if permutation_score > permutation_threshold:
        raise RuntimeError("Permutation gate failed; investigate leakage")
    del perm_model
    gc.collect()

    oof = np.zeros((len(y), class_count), dtype=np.float64)
    test_probabilities: list[np.ndarray] = []
    fold_reports: dict[str, Any] = {}
    healthy_index = class_labels.index("healthy")
    for fold_index, (outer_train, outer_val) in enumerate(folds):
        fold_dir = run_dir / "folds" / f"fold_{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        oof_path, test_path, report_path = fold_dir / "val_probs.npy", fold_dir / "test_probs.npy", fold_dir / "report.json"
        if oof_path.exists() and test_path.exists() and report_path.exists():
            oof[outer_val] = np.load(oof_path)
            test_probabilities.append(np.load(test_path))
            fold_reports[str(fold_index)] = json.loads(report_path.read_text(encoding="utf-8"))
            LOGGER.info("[fold %d] resumed completed predictions", fold_index)
            continue
        fold_started = time.perf_counter()
        set_global_seeds(args.seed + 101 * fold_index)
        tab_train_np, tab_test_np, _ = fold_tabular_features(train_meta, test_meta, train_numeric, test_numeric, outer_train)
        tab_tensor = torch.from_numpy(tab_train_np)
        test_tab_tensor = torch.from_numpy(tab_test_np)

        # Fold-local severity targets: healthy-referenced residuals, scaled.
        healthy_mask = np.zeros(len(y), dtype=bool)
        healthy_mask[outer_train] = y[outer_train] == healthy_index
        residualizer = HealthyResidualizer().fit(features_train, train_meta, healthy_mask)
        residuals = residualizer.transform(features_train, train_meta)
        aux_np = np.clip(residuals.loc[:, AUX_COLUMNS].to_numpy(dtype=np.float32) / 3.0, -3.0, 3.0)
        aux_tensor = torch.from_numpy(aux_np)
        # Curriculum ranks are computed on outer-training rows only; other
        # rows get a neutral weight and are never used for fitting anyway.
        rms_rank_np = np.full(len(y), 0.5, dtype=np.float32)
        rms_rank_np[outer_train] = pd.Series(rms[outer_train]).rank(pct=True).to_numpy(dtype=np.float32)
        rms_rank = torch.from_numpy(rms_rank_np)

        encoder_state = pretrain(spec_tensor, outer_train, args, device, amp, fold_index, fold_dir, fingerprint)
        training = train_fold(
            spec_tensor, tab_tensor, aux_tensor, rms_rank, y_tensor, outer_train, args, device, amp,
            fold_index, fold_dir, fingerprint, encoder_state, class_count,
        )
        model = load_ema_model(Path(training["best_path"]), spec_tensor, tab_tensor.shape[1], args, device, class_count)
        val_probs = predict_probs(model, spec_tensor[outer_val], tab_tensor[outer_val], device, args.batch_size, amp, not args.no_tta)
        test_probs = predict_probs(model, test_spec_tensor, test_tab_tensor, device, args.batch_size, amp, not args.no_tta)
        oof[outer_val] = val_probs
        test_probabilities.append(test_probs)
        fold_score = float(f1_score(y[outer_val], val_probs.argmax(axis=1), labels=np.arange(class_count), average="macro"))
        report = {
            **training, "outer_oof_macro_f1": fold_score, "seconds": time.perf_counter() - fold_started,
            "pretrain_rows": int(len(outer_train)), "test_used_for_fitting": False,
        }
        atomic_save_npy(oof_path, val_probs)
        atomic_save_npy(test_path, test_probs)
        atomic_write_json(report_path, report)
        fold_reports[str(fold_index)] = report
        LOGGER.info(
            "[fold %d] outer OOF macro-F1=%.5f | best inner=%.5f | elapsed=%s",
            fold_index, fold_score, training["best_inner_macro_f1"], format_seconds(report["seconds"]),
        )
        del model, tab_tensor, test_tab_tensor, aux_tensor, encoder_state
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
        "architecture": "order-spectrum transformer + masked pretrain + severity multi-task + SupCon + EMA + TTA",
        "aux_columns": list(AUX_COLUMNS),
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
            "path": str(submission_path), "sha256": sha256_file(submission_path),
            "label_distribution": submission["label"].value_counts().to_dict(),
        },
    }
    atomic_write_json(run_dir / "summary.json", summary)

    print("\n" + "=" * 72)
    print(f"MULTITASK OOF macro-F1={honest_metrics['macro_f1']:.5f} | untuned={untuned['macro_f1']:.5f} | strategy={strategy}")
    ci = honest_metrics["bootstrap_macro_f1"]
    print(f"CI95=[{ci['lower_95']:.5f}, {ci['upper_95']:.5f}] | dummy={dummy['macro_f1']:.5f} | permutation={permutation_score:.5f}")
    for label in class_labels:
        row = honest_metrics["per_class"][label]
        print(f"  {label:<15} recall={row['recall']:.4f} precision={row['precision']:.4f} f1={row['f1']:.4f} FN={row['false_negative']}")
    print("quiet-quartile error (Q0 quietest -> Q3 loudest):")
    for label, values in quartile_error.items():
        print(f"  {label:<15} " + "  ".join("n/a" if v is None else f"{v:.3f}" for v in values))
    print(f"submission: {submission_path} | sha256={summary['submission']['sha256']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
