# Kaggle Worker Setup & Execution Guide

## 1. Exporting an Assignment Package Locally

From the central coordinator machine:

```bash
ml-engine worker-export \
  --config configs/competitions/<comp>.yaml \
  --run-id <RUN_ID> \
  --model xgboost \
  --worker-id KAGGLE_001 \
  --platform kaggle
```

This creates `artifacts/worker_packages/outgoing/<WORKER_PACKAGE_ID>/` containing:
- Exact resolved `experiment_config.json`, `dataset_manifest.json`, `split_manifest.json`, and `fold_assignments.parquet`.
- `bootstrap/engine_distribution/ml_engine_src.zip` (complete engine package requiring zero internet access on Kaggle).
- `bootstrap/kaggle_requirements.txt` (compatible dependency pins that avoid reinstalling preinstalled CUDA/PyTorch stacks).
- `checksums.sha256`.

## 2. Executing on Kaggle (Offline-Safe)

1. Upload `artifacts/worker_packages/outgoing/<WORKER_PACKAGE_ID>/` as a private Kaggle Dataset (e.g., `/kaggle/input/worker-pkg`).
2. Attach the official competition dataset under `/kaggle/input/<competition-slug>`.
3. Open `notebooks/kaggle_worker_template.ipynb` on Kaggle (Internet OFF supported):

```python
import sys
from pathlib import Path

PACKAGE_DIR = Path("/kaggle/input/worker-pkg")
sys.path.insert(0, str(PACKAGE_DIR / "bootstrap" / "engine_distribution" / "ml_engine_src.zip"))

from ml_engine.workers.kaggle import KaggleWorkerAdapter
from ml_engine.workers.protocol import create_package_zip

worker = KaggleWorkerAdapter(worker_id="KAGGLE_001")
incoming_dir = worker.run_package(
    outgoing_package_dir=PACKAGE_DIR,
    explicit_data_dir=Path("/kaggle/input/<competition-slug>"),
)
create_package_zip(incoming_dir, Path("/kaggle/working") / f"{incoming_dir.name}.zip")
```

## 3. Importing Results Centrally

Download `<WORKER_PACKAGE_ID>.zip` from `/kaggle/working/` to your local machine and run:

```bash
ml-engine worker-import \
  --config configs/competitions/<comp>.yaml \
  --run-id <RUN_ID> \
  --package-path /path/to/<WORKER_PACKAGE_ID>.zip
```

The central importer verifies every SHA-256 checksum, confirms `dataset_hash` and `split_hash` match the run, validates OOF and test predictions, materializes the experiment into `artifacts/runs/<RUN_ID>/experiments/<EXP_ID>/`, and updates `artifacts/runs/<RUN_ID>/workers/KAGGLE_001/`.
