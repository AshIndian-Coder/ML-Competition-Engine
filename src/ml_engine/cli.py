from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import typer

from ml_engine.core.config import load_model_config, resolve_engine_config
from ml_engine.core.enums import EnsembleStrategy, WorkerPlatform
from ml_engine.core.exceptions import MLEngineError
from ml_engine.evaluation.reports import build_model_comparison_report, build_run_summary
from ml_engine.inference.predictor import InferencePredictor
from ml_engine.orchestration.competition import CompetitionOrchestrator
from ml_engine.reproduction.bundle import create_reproduction_bundle
from ml_engine.reproduction.verifier import verify_reproduction_bundle
from ml_engine.runtime.environment import capture_environment
from ml_engine.submission.validator import validate_submission_dataframe
from ml_engine.workers.kaggle import KaggleWorkerAdapter
from ml_engine.workers.local import LocalWorkerAdapter

app = typer.Typer(
    name="ml-engine",
    add_completion=False,
    no_args_is_help=True,
)


def _emit(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _build_orchestrator(
    config_path: Path,
    defaults_path: Path | None = None,
    runtime_path: Path | None = None,
    root_dir: Path | None = None,
) -> CompetitionOrchestrator:
    resolved_root = (root_dir or Path.cwd()).resolve()
    def_file = defaults_path or (resolved_root / "configs" / "defaults.yaml")
    engine_cfg = resolve_engine_config(
        competition_config_path=config_path,
        defaults_path=def_file if def_file.exists() else None,
        runtime_path=runtime_path,
    )
    return CompetitionOrchestrator(engine_cfg, root_dir=resolved_root)


@app.command("env-info")
def cmd_env_info(root_dir: Path = typer.Option(Path("."), "--root-dir")) -> None:
    _emit(capture_environment(root_dir.resolve()))


@app.command("validate-config")
def cmd_validate_config(
    config: Path = typer.Option(..., "--config", "-c"),
    defaults: Path | None = typer.Option(None, "--defaults"),
    runtime: Path | None = typer.Option(None, "--runtime"),
) -> None:
    resolved = resolve_engine_config(config, defaults_path=defaults, runtime_path=runtime)
    _emit(
        {
            "valid": True,
            "competition_id": resolved.competition.competition_id,
            "config": resolved.model_dump(mode="json"),
        }
    )


@app.command("inspect-dataset")
def cmd_inspect_dataset(
    config: Path = typer.Option(..., "--config", "-c"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    report = orch.inspect_dataset()
    _emit(
        {
            "passed": report.passed,
            "train_rows": report.train_rows,
            "test_rows": report.test_rows,
            "warnings": report.warnings,
            "errors": report.errors,
        }
    )


@app.command("init-run")
def cmd_init_run(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    manifest = orch.initialize_competition_run(run_id=run_id)
    _emit(manifest.model_dump(mode="json"))


@app.command("eda")
def cmd_eda(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    profile = orch.run_eda(run_id)
    _emit(profile)


@app.command("train-baseline")
def cmd_train_baseline(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    worker_id: str = typer.Option("LOCAL_001", "--worker-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    exp_ids = orch.run_baselines(run_id=run_id, worker_id=worker_id)
    _emit({"run_id": run_id, "baseline_experiment_ids": exp_ids})


@app.command("train-local")
def cmd_train_local(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    model: str = typer.Option("random_forest", "--model", "-m"),
    model_config_file: Path | None = typer.Option(None, "--model-config"),
    optimize: bool = typer.Option(False, "--optimize"),
    n_trials: int | None = typer.Option(None, "--n-trials"),
    worker_id: str = typer.Option("LOCAL_001", "--worker-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    if optimize:
        opt_res, exp_manifest = orch.optimize_and_train(
            run_id=run_id, model_family=model, n_trials=n_trials, worker_id=worker_id
        )
        _emit(
            {
                "optimization": {
                    "best_score": opt_res.best_score,
                    "best_params": opt_res.best_params,
                    "trials": opt_res.trials_completed,
                },
                "experiment": exp_manifest.model_dump(mode="json"),
            }
        )
        return
    params: dict[str, Any] = {}
    if model_config_file is not None:
        params = load_model_config(model_config_file).params
    exp_manifest = orch.run_candidate_experiment(
        run_id=run_id, model_family=model, model_params=params, worker_id=worker_id
    )
    _emit(exp_manifest.model_dump(mode="json"))


@app.command("resume-experiment")
def cmd_resume_experiment(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    experiment_id: str = typer.Option(..., "--experiment-id"),
    worker_id: str = typer.Option("LOCAL_001", "--worker-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    manifest = orch.resume_experiment(run_id=run_id, experiment_id=experiment_id, worker_id=worker_id)
    _emit(manifest.model_dump(mode="json"))


@app.command("worker-export")
def cmd_worker_export(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    model: str = typer.Option(..., "--model", "-m"),
    worker_id: str = typer.Option("KAGGLE_001", "--worker-id"),
    platform: WorkerPlatform = typer.Option(WorkerPlatform.KAGGLE, "--platform"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    exp_m, pkg_id, pkg_dir = orch.coordinator().assign_and_export(
        run_id=run_id,
        model_family=model,
        worker_id=worker_id,
        platform=platform,
    )
    _emit(
        {
            "run_id": run_id,
            "experiment_id": exp_m.experiment_id,
            "package_id": pkg_id,
            "package_dir": str(pkg_dir),
        }
    )


@app.command("worker-run")
def cmd_worker_run(
    package_dir: Path = typer.Option(..., "--package-dir"),
    data_dir: Path = typer.Option(..., "--data-dir"),
    output_dir: Path = typer.Option(..., "--output-dir"),
    worker_id: str = typer.Option("KAGGLE_001", "--worker-id"),
    platform: WorkerPlatform = typer.Option(WorkerPlatform.KAGGLE, "--platform"),
) -> None:
    if platform == WorkerPlatform.KAGGLE:
        adapter_k = KaggleWorkerAdapter(worker_id=worker_id)
        out = adapter_k.run_package(
            outgoing_package_dir=package_dir.resolve(),
            explicit_data_dir=data_dir.resolve(),
            output_package_dir=output_dir.resolve(),
        )
    else:
        adapter_l = LocalWorkerAdapter(worker_id=worker_id)
        out = adapter_l.run_package(
            outgoing_package_dir=package_dir.resolve(),
            data_dir=data_dir.resolve(),
            incoming_output_dir=output_dir.resolve(),
        )
    _emit({"status": "completed", "incoming_package_dir": str(out)})


@app.command("worker-import")
def cmd_worker_import(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    package_path: Path = typer.Option(..., "--package-path"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    bundle = orch.load_bundle()
    test_ids = bundle.test_df[orch.engine_config.competition.id_column].astype(str).tolist()
    report = orch.coordinator().collect_worker_result(
        run_id=run_id,
        package_source=package_path.resolve(),
        competition_config=orch.engine_config.competition,
        expected_test_ids=test_ids,
        strict=True,
    )
    _emit(report.model_dump(mode="json"))


@app.command("inspect-artifacts")
def cmd_inspect_artifacts(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    summary = build_run_summary(orch.artifact_store, run_id)
    _emit(summary)


@app.command("compare-experiments")
def cmd_compare_experiments(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    report = build_model_comparison_report(orch.artifact_store, run_id)
    _emit(report)


@app.command("evaluate-ensemble")
def cmd_evaluate_ensemble(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    strategy: EnsembleStrategy = typer.Option(EnsembleStrategy.WEIGHTED, "--strategy"),
    experiment_ids: list[str] | None = typer.Option(None, "--exp-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    manifests = orch.build_ensembles(
        run_id=run_id,
        experiment_ids=experiment_ids if experiment_ids else None,
        strategies=[strategy],
    )
    _emit([m.model_dump(mode="json") for m in manifests])


@app.command("select-champion")
def cmd_select_champion(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    champ = orch.promote_best(run_id)
    _emit(champ.model_dump(mode="json"))


@app.command("inspect-champion")
def cmd_inspect_champion(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    champ = orch.artifact_store.load_champion(run_id)
    history = [r.model_dump(mode="json") for r in orch.artifact_store.read_promotion_history(run_id)]
    _emit({"champion": champ.model_dump(mode="json"), "promotion_history": history})


@app.command("rollback-champion")
def cmd_rollback_champion(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    reason: str = typer.Option("Operator requested rollback", "--reason"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    champ = orch.artifact_store.rollback_champion(run_id, rationale=reason)
    _emit(champ.model_dump(mode="json"))


@app.command("predict")
def cmd_predict(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    output_parquet: Path | None = typer.Option(None, "--output"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    predictor = InferencePredictor(orch.artifact_store)
    preds = predictor.predict_champion(run_id, orch.load_bundle(), orch.problem_spec(run_id))
    if output_parquet is not None:
        output_parquet.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(output_parquet, index=False)
    _emit({"run_id": run_id, "rows": len(preds), "columns": list(preds.columns)})


@app.command("build-submission")
def cmd_build_submission(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    sub_id, sdir, report = orch.generate_submission(run_id)
    _emit(
        {
            "submission_id": sub_id,
            "submission_csv": str(sdir / "submission.csv"),
            "validation": report.model_dump(mode="json"),
        }
    )


@app.command("validate-submission")
def cmd_validate_submission(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    submission_csv: Path = typer.Option(..., "--submission-csv"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    bundle = orch.load_bundle()
    problem = orch.problem_spec(run_id)
    sub_df = pd.read_csv(submission_csv)
    test_ids = bundle.test_df[problem.id_column].astype(str).tolist()
    report = validate_submission_dataframe(
        submission_id=submission_csv.stem,
        submission_df=sub_df,
        competition=orch.engine_config.competition,
        problem=problem,
        expected_ids=test_ids,
        sample_submission_df=bundle.sample_submission_df,
        strict=True,
    )
    _emit(report.model_dump(mode="json"))


@app.command("record-upload")
def cmd_record_upload(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    submission_id: str = typer.Option(..., "--submission-id"),
    notes: str = typer.Option("", "--notes"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    csv_path = orch.artifact_store.submission_dir(run_id, submission_id) / "submission.csv"
    rec = orch.upload_registry(run_id).record_upload(run_id, submission_id, csv_path, notes=notes)
    _emit(rec)


@app.command("record-leaderboard")
def cmd_record_leaderboard(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    submission_id: str = typer.Option(..., "--submission-id"),
    public_score: float = typer.Option(..., "--public-score"),
    rank: int | None = typer.Option(None, "--rank"),
    notes: str = typer.Option("", "--notes"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    rec = orch.leaderboard_history(run_id).record_observation(
        run_id=run_id,
        submission_id=submission_id,
        public_score=public_score,
        metric=orch.engine_config.competition.metric,
        rank=rank,
        notes=notes,
    )
    _emit(rec)


@app.command("build-reproduction")
def cmd_build_reproduction(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    submission_id: str | None = typer.Option(None, "--submission-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    bundle_id, bdir, manifest = create_reproduction_bundle(
        artifact_store=orch.artifact_store,
        run_id=run_id,
        submission_id=submission_id,
        rtol=orch.engine_config.reproduction.rtol,
        atol=orch.engine_config.reproduction.atol,
        root_dir=orch.paths.root_dir,
    )
    _emit({"bundle_id": bundle_id, "bundle_dir": str(bdir), "manifest": manifest.model_dump(mode="json")})


@app.command("verify-reproduction")
def cmd_verify_reproduction(
    config: Path = typer.Option(..., "--config", "-c"),
    run_id: str = typer.Option(..., "--run-id"),
    bundle_id: str = typer.Option(..., "--bundle-id"),
    root_dir: Path = typer.Option(Path("."), "--root-dir"),
) -> None:
    orch = _build_orchestrator(config, root_dir=root_dir)
    v_report = verify_reproduction_bundle(
        artifact_store=orch.artifact_store,
        run_id=run_id,
        bundle_id=bundle_id,
        bundle=orch.load_bundle(),
        competition_config=orch.engine_config.competition,
        root_dir=orch.paths.root_dir,
        strict=True,
    )
    _emit(v_report.model_dump(mode="json"))


def main(argv: list[str] | None = None) -> int:
    try:
        app(args=argv, standalone_mode=False)
        return 0
    except MLEngineError as exc:
        typer.echo(
            json.dumps(
                {"error": type(exc).__name__, "message": exc.message, "details": exc.details},
                default=str,
            ),
            err=True,
        )
        if argv is None:
            sys.exit(exc.exit_code)
        return exc.exit_code
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
        if argv is None:
            raise
        return code


if __name__ == "__main__":
    main()
