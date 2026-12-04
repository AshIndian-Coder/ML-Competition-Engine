#!/usr/bin/env python
"""Final Factory Doctor pipeline — one command, all confirmed levers.

Stages (each resumable, fold-isolated, with dummy + permutation gates):

1. CatBoost  on v2v3 physics features
   + machine-conditional healthy residuals   (--residual-features)
   + confident-learning label cleaning      (--clean-labels)
   + two rounds of test self-training       (--pseudo-label --pseudo-rounds 2)
   (quiet-fault synthesis was implemented and REJECTED on full data:
   -0.0029 OOF vs the identical run without it; --augment-faults remains
   only as an ablation flag.)
2. LightGBM on the same representation + cleaning + self-training
   (model-family diversity: different errors, exploited by the stacker).
3. Nested logistic stacking of every validated OOF source, including the
   already-trained raw CNN and spectrum encoder, with nested class-bias
   evaluation, bootstrap CI, and a validated id,label submission.

Deliberately EXCLUDED (measured, no honest gain): multi-seed averaging
(+0.0000), third self-training rounds, harmonic-comb RPM search (hurts).

The script reuses canonical run directories, so completed stages are skipped
and interrupted stages resume.  It never uploads anything; it prints the
honest OOF and a ship/no-ship recommendation against the current best.

Usage:
    .venv\\Scripts\\python.exe scripts\\final_factory_doctor.py --device gpu
    .venv\\Scripts\\python.exe scripts\\final_factory_doctor.py --skip-train   # re-stack only
    .venv\\Scripts\\python.exe scripts\\final_factory_doctor.py --dry-run      # print plan
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from train_factory_doctor import DEFAULT_CONFIG, load_competition_config, load_tables  # noqa: E402
from pilot_factory_doctor_v3 import sha256_file, utc_now, write_json  # noqa: E402

ARTIFACTS = REPO_ROOT / "artifacts/factory_doctor"
FINAL_DIR = ARTIFACTS / "final"
CURRENT_BEST_OOF = 0.96888  # full stack: specialists + low-LR boosting + long transformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--augment-faults", action="store_true", help="Rejected on full data (-0.0029 OOF); kept only for ablation")
    parser.add_argument("--augment-per-class", type=int, default=2000)
    parser.add_argument("--pseudo-rounds", type=int, default=2)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="DANGER: wipes the canonical run dirs first")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--exclude", default="", help="Comma-separated stack source names to skip (e.g. multitask)")
    parser.add_argument("--smoke", action="store_true", help="Tiny plumbing check; skips stacking")
    return parser.parse_args()


def completed(run_dir: Path) -> bool:
    return (run_dir / "oof_probs.npy").exists() and (run_dir / "test_probs.npy").exists()


def run_stage(name: str, command: list[str], run_dir: Path, args: argparse.Namespace) -> None:
    if completed(run_dir):
        print(f"[stage {name}] already complete -> {run_dir}")
        return
    if args.dry_run:
        print(f"[stage {name}] would run: {' '.join(command)}")
        return
    print(f"[stage {name}] running: {' '.join(command)}", flush=True)
    started = time.perf_counter()
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    print(f"[stage {name}] finished in {time.perf_counter() - started:.1f}s", flush=True)
    if not completed(run_dir):
        raise RuntimeError(f"Stage {name} finished without OOF/test probabilities")


def main() -> None:
    args = parse_args()
    python = sys.executable

    catboost_dir = ARTIFACTS / ("run_refine_aug" if args.augment_faults else "run_refine_res")
    lgbm_dir = ARTIFACTS / "run_refine_lgbm_res"

    catboost_cmd = [
        python, "scripts/refine_factory_doctor.py",
        "--run-dir", str(catboost_dir.relative_to(REPO_ROOT)),
        "--device", args.device,
        "--feature-set", "v2v3",
        "--clean-labels",
        "--pseudo-label",
        "--pseudo-rounds", str(args.pseudo_rounds),
        "--residual-features",
    ]
    if args.augment_faults:
        catboost_cmd.extend(["--augment-faults", "--augment-per-class", str(args.augment_per_class)])
    lgbm_cmd = [
        python, "scripts/refine_factory_doctor_lgbm.py",
        "--run-dir", str(lgbm_dir.relative_to(REPO_ROOT)),
        "--clean-labels",
        "--pseudo-label",
        "--pseudo-rounds", str(args.pseudo_rounds),
        "--residual-features",
    ]
    if args.fresh:
        catboost_cmd.append("--fresh")
        lgbm_cmd.append("--fresh")
    if args.smoke:
        catboost_cmd.extend(["--smoke", "--augment-per-class", "200"])
        lgbm_cmd.extend(["--smoke"])
        catboost_dir = ARTIFACTS / "smoke_final_catboost"
        lgbm_dir = ARTIFACTS / "smoke_final_lgbm"
        for command, directory in ((catboost_cmd, catboost_dir), (lgbm_cmd, lgbm_dir)):
            command[command.index("--run-dir") + 1] = str(directory.relative_to(REPO_ROOT))

    if not args.skip_train:
        run_stage("catboost_residual_augmented", catboost_cmd, catboost_dir, args)
        run_stage("lightgbm_residual", lgbm_cmd, lgbm_dir, args)
    if args.smoke:
        print("smoke stages complete; stacking skipped (subset shapes differ from full OOF sources)")
        return

    # Every validated probability source, newest levers last.  Missing runs
    # are skipped with a warning instead of crashing the final stack.
    sources: list[tuple[str, Path]] = [
        ("spectrum", ARTIFACTS / "run_spectrum"),
        ("refine", ARTIFACTS / "run_refine"),
        ("lgbm", ARTIFACTS / "run_refine_lgbm"),
        ("refine_res", ARTIFACTS / "run_refine_res"),
        ("lgbm_res", lgbm_dir),
    ]
    if args.augment_faults:
        sources.append(("refine_aug", catboost_dir))
    # Binary healthy-vs-fault specialists (targeted at the dominant error
    # axis); included automatically once their run has completed.
    for fault in ("imbalance", "bearing_fault", "misalignment"):
        sources.append((f"spec_{fault}", ARTIFACTS / "run_specialist" / f"healthy_vs_{fault}"))
    # Multi-task order-spectrum transformer (pretrain + severity heads +
    # SupCon + EMA + TTA); included automatically once its run completes.
    sources.append(("multitask", ARTIFACTS / "run_multitask"))
    # Low-LR / long-schedule variants of the two boosting families.
    sources.append(("refine_lr", ARTIFACTS / "run_refine_lr"))
    sources.append(("lgbm_lr", ARTIFACTS / "run_refine_lgbm_lr"))
    stack_cmd = [python, "scripts/stack_factory_doctor_models.py", "--output-dir", str(FINAL_DIR.relative_to(REPO_ROOT))]
    included: list[str] = []
    excluded = {name.strip() for name in args.exclude.split(",") if name.strip()}
    for name, directory in sources:
        if name in excluded:
            continue
        oof, test = directory / "oof_probs.npy", directory / "test_probs.npy"
        if oof.exists() and test.exists():
            stack_cmd.extend(["--extra", f"{name}={oof.relative_to(REPO_ROOT)},{test.relative_to(REPO_ROOT)}"])
            included.append(name)
        else:
            print(f"[stack] source '{name}' missing -> skipped ({directory})")
    if args.dry_run:
        print(f"[stack] would run: {' '.join(stack_cmd)}")
        return
    subprocess.run(stack_cmd, cwd=REPO_ROOT, check=True)

    summary = json.loads((FINAL_DIR / "summary.json").read_text(encoding="utf-8"))
    honest = float(summary["honest_metrics"]["macro_f1"])

    # Submission contract: exact id,label columns, sample order, 10k unique
    # ids, only known labels.  Checked locally before every upload decision.
    competition = load_competition_config(DEFAULT_CONFIG)
    _, test_meta, _, sample = load_tables(competition)
    submission = pd.read_csv(FINAL_DIR / "submission.csv")
    assert list(submission.columns) == ["id", "label"], "submission columns must be id,label"
    assert len(submission) == 10000 and submission["id"].is_unique, "need 10,000 unique ids"
    assert submission["id"].tolist() == sample[competition.submission_id_column].astype(str).tolist(), "id order mismatch"
    assert set(submission["label"]).issubset(set(competition.class_labels)), "unknown label"
    assert not submission["label"].isna().any(), "missing predictions"
    _ = test_meta  # loaded for completeness of the contract check

    sha = sha256_file(FINAL_DIR / "submission.csv")
    decision = "SHIP" if honest > CURRENT_BEST_OOF else "KEEP CURRENT BEST"
    manifest = {
        "created_at": utc_now(),
        "levers": {
            "features": "v2v3 physics + order-tracked + envelope",
            "residual_features": True,
            "quiet_fault_augmentation": bool(args.augment_faults),
            "confident_learning_cleaning": True,
            "self_training_rounds": args.pseudo_rounds,
            "families": ["catboost", "lightgbm", "raw_cnn", "spectrum_encoder"],
            "multi_seed": "excluded (measured +0.0000)",
        },
        "included_sources": included,
        "honest_oof_macro_f1": honest,
        "previous_best_oof": CURRENT_BEST_OOF,
        "decision": decision,
        "submission": {"path": str(FINAL_DIR / "submission.csv"), "sha256": sha, "validated": True},
    }
    write_json(FINAL_DIR / "pipeline_manifest.json", manifest)
    print("\n" + "=" * 70)
    print(f"FINAL honest OOF macro-F1 = {honest:.5f} | previous best = {CURRENT_BEST_OOF:.5f} | {decision}")
    print(f"sources: {included}")
    print(f"submission: {FINAL_DIR / 'submission.csv'} | sha256={sha}")
    print("CSV contract validated: id,label | 10,000 unique ids | sample order | known labels")
    print("=" * 70)


if __name__ == "__main__":
    main()
