# Factory Doctor Production Trainer

`scripts/train_factory_doctor.py` is a competition-specific, leakage-safe CatBoost
trainer for the Factory Doctor vibration task. It is designed to be the run you
trust: every score is out-of-fold, every preprocessing step is fold-local, and a
run can be interrupted and resumed without losing completed work.

The trainer uses the repository's physics-informed feature set from
`src/ml_engine/features/factory_doctor.py` and builds a 5-fold OOF ensemble on
the laptop GPU. It does not modify the generic engine pipeline.

## Installation

CatBoost is already part of the optional `boosting` extra:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[boosting]"
# or, if the environment already exists:
.venv\Scripts\python.exe -m pip install catboost
```

Verify the GPU is visible:

```powershell
.venv\Scripts\python.exe -c "from catboost.utils import get_gpu_device_count; print(get_gpu_device_count())"
```

## Smoke test (safe, uses a 1,200-row stratified subset)

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor.py --smoke --fresh
```

The smoke run writes to `artifacts/factory_doctor/smoke/`. It exercises the full
path: metadata/signal audit, split-first CV, fold-local imputation and feature
extraction, inner-holdout early stopping, GPU training, OOF scoring, dummy and
shuffled-target gates, bias tuning, and submission validation.

## Full training (RTX 5050, 8 GB VRAM)

The defaults match `configs/models/factory_doctor_catboost.yaml`: 5 folds, three
seeds (`42,2024,7`), 1,200 iterations, depth 7, learning rate 0.035, early
stopping 150. The final model for each fold/seed is refit on the complete fold
using the tree count selected on the inner holdout.

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor.py --run-dir artifacts\factory_doctor\run_prod --device gpu
```

Expected wall time is roughly 20-45 minutes on the RTX 5050. The first CatBoost
GPU fit includes an approximately 8-30 second CUDA warmup; later fits in the same
process are much faster. If CUDA fails, the trainer retries the fit on CPU,
records `force_cpu` in `state.json`, and continues instead of silently losing the
run.

To emphasize the minority classes, add a mild class-weight exponent:

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor.py --run-dir artifacts\factory_doctor\run_prod --device gpu --class-weight-power 0.5
```

To explicitly target a minimum per-class recall during OOF bias tuning:

```powershell
--recall-floor 0.95
```

Both options change the run fingerprint, so use `--fresh` or a new `--run-dir`
when comparing them.

## Stop and resume

Press `Ctrl+C` at any point. The trainer writes `state.json`, keeps the in-progress
CatBoost snapshot, and prints the exact resume command. Run that same command
again:

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor.py --run-dir artifacts\factory_doctor\run_prod --device gpu
```

Completed folds/seeds are skipped, cached fold features are reused, and an
in-progress probe/final fit resumes from its `.cbsnapshot` file. Use `--fresh`
only when you intend to delete the run directory and start over.

Snapshot interval defaults to 30 seconds for a full run and 5 seconds for smoke.
At worst, up to one interval of iterations is lost if the process is killed.

## What is fitted where

For each outer fold:

1. The outer validation rows are held out before anything is fitted.
2. `FoldMetadataImputer` learns numeric medians and categorical modes from the
   fold's training metadata only.
3. `FactoryDoctorFeatureExtractor` learns category levels and bearing references
   from the fold's training rows only, then transforms train/validation/test.
4. A stratified inner holdout (10% by default) inside the training fold selects
   the best tree count. The untouched outer validation fold is never used for
   early stopping.
5. The final model is refit on the complete outer training fold for that tree
   count and predicts the outer validation fold and test set.
6. Test probabilities are averaged over every fold and seed.

The competition test set is never fitted, tuned, or used to select features,
iterations, biases, or thresholds.

## Hard gates and honest metrics

- **Dummy OOF**: fold-prior `DummyClassifier`-equivalent macro-F1. The trained
  model must beat it by at least 0.05.
- **Shuffled-target gate**: a model trained on permuted labels on fold 0 must
  score near chance. A failure aborts the run unless
  `--allow-sanity-failure` is supplied. Investigate duplicate signals, ID-like
  columns, or target leakage before overriding.
- **Audits**: missing values, ID uniqueness, train/test ID overlap, sample
  submission coverage, unknown bearing models, categorical drift, duplicate
  signals, conflicting labels for identical signals, high-cardinality columns,
  and suspicious single-feature target association. Warnings are printed and
  saved under `audits/`.
- **Bias tuning**: per-class log-probability offsets are tuned for macro-F1.
  The reported tuned score is **nested**: biases are learned on other folds' OOF
  rows and applied to the held-out fold. The in-sample tuned score is stored in
  `class_bias.json` for audit but is never the headline number.
- **False negatives**: every report includes per-class recall, precision, F1,
  support, false-negative count, false-negative rate, and the confusion matrix.
- **Confidence interval**: a 1,000-sample bootstrap 95% CI is reported for the
  selected OOF predictions.

The headline is `OOF selected`, which is either the untuned out-of-fold score or
the honest nested bias-tuned score, whichever the nested comparison supports.

## Artifacts

| Path | Contents |
| --- | --- |
| `state.json` | Run fingerprint, completed folds/seeds, sanity results, bias selection, status |
| `split_manifest.json`, `splits.npz` | Split-first fold assignments and per-fold class counts |
| `audits/metadata_audit.json` | Metadata, ID, drift, bearing, and target-association audit |
| `audits/audit.json` | Metadata + signal audit |
| `audits/feature_association_fold_0.json` | Top fold-0 feature/target MI (diagnostic only) |
| `cache/` | Fold-local feature matrices, reusable on resume |
| `models/` | Probe and final CatBoost models plus metadata |
| `snapshots/` | CatBoost `.cbsnapshot` files for interrupted fits |
| `predictions/` | Per fold/seed validation and test probabilities, per-seed metrics |
| `oof_predictions.parquet` | OOF probabilities, true labels, tuned/untuned predictions |
| `test_predictions.parquet` | Test probabilities and predictions |
| `class_bias.json` | Nested biases, final biases, selection decision, bootstrap |
| `oof_metrics.json` | Full OOF metrics for untuned/tuned selected predictions |
| `summary.json` | Final machine-readable run summary |
| `smoke_submission.csv` / `submission.csv` | Validated submission in sample-submission ID order |
| `*_unbiased.csv` | Audit copy without bias tuning |
| `logs/train.log` | Complete terminal log, including progress lines |

## Interpreting the terminal

CatBoost's GPU implementation does not support Python callbacks, so the trainer
disables CatBoost's own verbose output and reads the per-iteration metrics
CatBoost writes under `catboost_info/`. A background monitor prints one line
every `--log-every` iterations (0, 50, 100, ... by default) for each probe fit
and each final fold refit:

```text
PROGRESS [fold 0/seed 42/probe][GPU] iter   50/1200 | learn_loss=0.51234 | val_loss=0.61234 | val_macroF1=0.81234 | val_acc=0.84567 | lr=0.03500 | elapsed=1m 03s | eta=18m 47s
```

`learn_loss` is the multiclass log loss. `val_loss`, `val_macroF1`, and `val_acc`
come from the inner early-stopping holdout, never the outer validation fold. The
ETA comes from CatBoost's own `time_left.tsv`; the learning rate is constant and
shown on every line. If CatBoost never writes the TSV files, the trainer logs a
warning and continues, so a monitor problem cannot fail or fake a run.

At the end of each fold/seed the trainer prints per-class recall/FN/FNR. The final
report prints the untuned OOF, nested tuned OOF, selected strategy, dummy,
permutation gate, bootstrap CI, per-fold scores, and submission SHA-256.

## Determinism notes

CatBoost GPU training is not bitwise deterministic. The split, feature
engineering, imputation, seeds, and class ordering are deterministic, but GPU
floating-point reduction order can change fitted trees slightly. Final numbers
should be close across reruns, not identical. Use `--device cpu` if bitwise
reproducibility is more important than speed.

## Troubleshooting

- **`catboost is not installed`** — install the `boosting` extra (above).
- **`--device gpu` reports no GPU** — update the NVIDIA driver; `nvidia-smi`
  should show the RTX 5050. CatBoost requires driver 450+.
- **GPU memory error** — the trainer automatically retries the fit on CPU and
  records `force_cpu`. Close other GPU applications for full speed.
- **Shuffled-target gate fails** — do not submit. Inspect `audits/audit.json`,
  duplicate signal counts, and whether any ID/target-derived column entered the
  feature matrix. Use `--fresh` after fixing data/code.
- **Bias tuning does not improve** — the trainer keeps unbiased predictions. This
  is the intended honest behavior; it is not a bug.
- **Run configuration changed** — the state fingerprint blocks mixing runs.
  Reuse the original command, choose a new `--run-dir`, or use `--fresh`.

## 1D-CNN on the raw signal (experiment)

`scripts/train_factory_doctor_cnn.py` learns directly from the vibration
waveform to try to add information the hand-engineered physics features miss.
It trains a compact 1D-CNN on two per-signal channels (z-scored raw signal and
z-scored first difference), produces fold-isolated OOF probabilities, and stacks
them with the CatBoost OOF from `artifacts/factory_doctor/run_prod_v2`.

This is an experiment, not a replacement for the CatBoost baseline. The script
selects the candidate with the best **honest nested OOF macro-F1** across:

1. `cnn` — CNN probabilities only.
2. `catboost` — the CatBoost source probabilities, re-scored with the same
   nested bias-tuning procedure.
3. `stack_lr` — fold-nested logistic regression on CNN + CatBoost probabilities
   and their log-probabilities.
4. `blend` — fold-nested probability blend of CNN and CatBoost.

If CatBoost or a near-identical blend wins, keep `run_prod_v2/submission.csv`.
Do not submit a candidate just because it is newer.

### Environment

PyTorch is intentionally not a repository dependency; install the CUDA build
that matches the machine once:

```powershell
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Smoke test (plumbing only)

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor_cnn.py --smoke --fresh --device gpu
```

The smoke run uses 1,200 rows, 2 folds, 1 seed, and 10 epochs, writing to
`artifacts/factory_doctor/smoke_cnn/`. Its scores are plumbing checks, **not**
leaderboard estimates. It exercises the permutation gate, CNN OOF collection,
stacking, nested bias tuning, and submission validation, and writes per-epoch
checkpoints so resume can be tested. Because the smoke subset uses different
fold partitions than the full CatBoost run, the CatBoost alignment warning is
expected; stacking is still computed, but its smoke score is not honest
evidence.

### Full run

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor_cnn.py --run-dir artifacts\factory_doctor\run_cnn --device gpu
```

Defaults: 5 stratified folds matching `run_prod_v2`, seeds `42,2024,7`, 40
probe epochs, batch 128, base width 32, inner-holdout early stopping (10%,
patience 8), AdamW with warmup + cosine decay, AMP, fold-local full refit using
the probe's best epoch, and test probabilities averaged over folds and seeds.
Expect roughly 1–3 hours on the RTX 5050 depending on early stopping and refit
length; every stage prints loss, accuracy, LR, rows/s, elapsed time, and ETA.

The script asserts that the CatBoost OOF `fold` assignment matches the CNN fold
assignment exactly for a full run. If it does not, the stack would mix
out-of-fold predictions from different partitions; the run aborts instead of
reporting a fake improvement. It also re-evaluates the CatBoost candidate with
the nested bias procedure and logs an alignment sanity check (the reference run
reproduces 0.9582885 and the same test labels).

Useful options:

```powershell
--no-stack                      # evaluate the CNN alone
--stack-c 0.3                   # stronger/weaker logistic-stack regularisation
--no-bias-tuning                # skip class-bias tuning for every candidate
--recall-floor 0.95             # bias tuning targets a minimum per-class recall
--class-weight-power 0.5        # emphasize minority classes in the CNN loss
--no-refit-full                 # use the inner-holdout probe model for predictions
--no-amp                        # disable CUDA mixed precision
--skip-permutation              # skip the shuffled-target gate (not recommended)
```

Stacking, bias-tuning, submission, and gate-toggle options are deliberately
excluded from the CNN fingerprint, so a completed CNN run can be re-scored with
different stacking settings without retraining. Training-relevant options
(folds, seeds, epochs, architecture, augmentation, subset, refit choice) are
fingerprinted and require a new `--run-dir` when changed.

### Stop and resume

Press `Ctrl+C` or use `--time-budget-minutes N` to stop cleanly between epochs.
The script prints the exact resume command and writes an atomic checkpoint after
every epoch (model, optimizer, AMP scaler, epoch, history, RNG state). Rerun the
same command without `--fresh`:

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor_cnn.py --run-dir artifacts\factory_doctor\run_cnn --device gpu
```

Completed folds/seeds and cached validation/test probabilities are skipped.
Changing device between CPU and GPU works, but GPU and CPU floating point are
not bitwise identical.

### What is fitted where

For each outer fold and seed:

1. Outer validation rows are held out before any signal channel is built.
2. Channels are normalized **per row** (no dataset, fold, or test statistics),
   so the transform cannot leak across rows.
3. A stratified inner holdout inside the fold's training rows selects the best
   epoch by macro-F1. The outer validation fold is never used for early
   stopping, iteration selection, or stacking hyperparameters.
4. The model is refit on 100% of the outer training fold for `best_epoch + 1`
   epochs with the same LR trajectory, then predicts the outer validation fold
   and the test set. Use `--no-refit-full` to skip this step.
5. Test probabilities are averaged over all folds and seeds.
6. `stack_lr` and `blend` hyperparameters are selected on other folds' OOF rows
   and applied to the held-out fold; their test predictions use the full-OOF
   fit. Bias offsets use the same nested protocol.

The shuffled-target gate trains on permuted fold-0 training labels and scores
the untouched true labels. A macro-F1 above the chance threshold aborts the run
unless `--allow-sanity-failure` is supplied.

### Outputs

| Path | Contents |
| --- | --- |
| `models/cnn_f*_s*_probe_*.pt` | Per-epoch probe checkpoints (best + last) |
| `models/cnn_f*_s*_final_last.pt` | Completed full-fold refit checkpoint |
| `models/cnn_f*_s*_history.json` | Per-epoch loss, accuracy, LR, timing |
| `predictions/cnn_f*_s*_val_probs.npy` | Fold/seed OOF probabilities |
| `predictions/cnn_f*_s*_test_probs.npy` | Fold/seed test probabilities |
| `predictions/cnn_oof_probs.npy` | Seed-averaged CNN OOF probabilities |
| `predictions/cnn_test_probs.npy` | Fold/seed-averaged CNN test probabilities |
| `oof_predictions.parquet` | True labels, fold, predictions and probabilities for every candidate |
| `test_predictions.parquet` | Test predictions and probabilities for every candidate |
| `candidate_scores.json` | Untuned/nested-tuned metrics, biases, bootstrap CIs, ranking |
| `class_bias.json` | Selected and nested per-class biases, final in-sample audit fit |
| `oof_metrics.json` | Headline OOF metrics for the selected candidate |
| `summary.json` | Machine-readable run summary, timings, alignment and gate results |
| `submission.csv` | Selected candidate in sample-submission ID order |
| `submission_unbiased.csv` | Audit copy without bias tuning |
| `logs/train.log` | Complete terminal log |

`submission.csv` is validated against `sample_submission.csv`: exactly the
`id,label` columns, 10,000 rows, every test id once in sample order, and only
the five known labels.

## Order-synchronous spectrum encoder

`scripts/train_factory_doctor_spectrum.py` is the representation-learning
companion to the raw-waveform CNN. It uses five channels: fixed-Hz spectrum,
RPM-normalized order spectrum, and three RPM-normalized bearing-envelope
spectra. A masked-spectrum autoencoder pretrains each fold's encoder before
supervised fine-tuning. Metadata scaling, categories and pretraining are
outer-fold-local; test rows remain prediction-only.

Smoke test:

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor_spectrum.py --smoke --fresh --device cpu --run-dir artifacts\factory_doctor\smoke_spectrum
```

Full GPU run:

```powershell
.venv\Scripts\python.exe scripts\train_factory_doctor_spectrum.py --run-dir artifacts\factory_doctor\run_spectrum --device gpu --fresh
```

Resume by repeating the command without `--fresh`. Each epoch checkpoints the
model, optimizer, AMP scaler and RNG; completed fold predictions are skipped.
The script writes `oof_probs.npy` and `test_probs.npy` in the config class
order, plus `summary.json` and a validated `submission.csv`.

After a full run, add it to the existing CNN+CatBoost stack:

```powershell
.venv\Scripts\python.exe scripts\stack_factory_doctor_models.py --extra spectrum=artifacts\factory_doctor\run_spectrum\oof_probs.npy,artifacts\factory_doctor\run_spectrum\test_probs.npy --output-dir artifacts\factory_doctor\stack_spectrum
```

Upload the new stack only if its honest nested OOF beats the previous stack's
0.96367. The spectrum model's own submission is not automatically preferred.

