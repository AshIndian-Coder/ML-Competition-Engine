# Competition Operating Playbook

## Phase 1: Dataset Release & Configuration
1. Place official immutable competition files into `data/raw/<competition_id>/`.
2. Copy `configs/competitions/example.yaml` to `configs/competitions/<competition_id>.yaml` and populate verified task type, modality, `id_column`, `target_columns`, official `metric`, validation strategy, and submission schema.
3. Validate configuration and dataset integrity:
   ```bash
   ml-engine validate-config -c configs/competitions/<competition_id>.yaml
   ml-engine inspect-dataset -c configs/competitions/<competition_id>.yaml
   ```

## Phase 2: Run Initialization, Splits & EDA
1. Initialize the run and persist immutable dataset and validation split manifests:
   ```bash
   ml-engine init-run -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN
   ml-engine eda -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN
   ```
2. Review `outputs/reports/RUN_MAIN_data_profile.html` and the `problem_analysis` section of `data_profile.json` to confirm group/temporal leakage checks.

## Phase 3: Baselines & Multi-Worker Experimentation
1. Establish local dummy + linear/simple ML baselines:
   ```bash
   ml-engine train-baseline -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN
   ```
2. Train local candidates on HP Victus (CPU / 8 GB VRAM GPU) and export heavier experiments to Kaggle workers:
   ```bash
   ml-engine train-local -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN -m lightgbm --optimize
   ml-engine worker-export -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN -m catboost --worker-id KAGGLE_001
   ```
3. Import completed Kaggle packages:
   ```bash
   ml-engine worker-import -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN --package-path <ZIP_OR_DIR>
   ```

## Phase 4: Ensembling, Champion Selection & Submission
1. Compare all CV-compatible models and evaluate ensembles (`mean`, `weighted`, `rank_average`, `stacking`):
   ```bash
   ml-engine compare-experiments -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN
   ml-engine evaluate-ensemble -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN --strategy weighted
   ml-engine evaluate-ensemble -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN --strategy stacking
   ```
2. Promote champion strictly by validated OOF score (never public LB) and build/validate the submission:
   ```bash
   ml-engine select-champion -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN
   ml-engine build-submission -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN
   ```

## Phase 5: Upload Tracking, Leaderboard Logging & Reproduction
1. Log manual submission uploads and public leaderboard scores:
   ```bash
   ml-engine record-upload -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN --submission-id <SUB_ID>
   ml-engine record-leaderboard -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN --submission-id <SUB_ID> --public-score <SCORE>
   ```
2. Build and verify the final reproduction bundle before competition close:
   ```bash
   ml-engine build-reproduction -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN --submission-id <SUB_ID>
   ml-engine verify-reproduction -c configs/competitions/<competition_id>.yaml --run-id RUN_MAIN --bundle-id <BUNDLE_ID>
   ```
