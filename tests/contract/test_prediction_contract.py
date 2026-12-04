from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_engine.core.enums import DataModality, MetricDirection, TaskType
from ml_engine.core.exceptions import DataValidationError
from ml_engine.evaluation.oof import validate_oof_predictions, validate_test_predictions
from ml_engine.problem.spec import ProblemSpec


@pytest.mark.contract
def test_prediction_contracts_enforce_class_order_coverage_and_probability_bounds() -> None:
    problem = ProblemSpec(
        competition_id="contract_comp",
        task_type=TaskType.MULTICLASS,
        modality=DataModality.TABULAR,
        metric="log_loss",
        metric_direction=MetricDirection.MINIMIZE,
        id_column="id",
        feature_columns=["f1"],
        target_columns=["label"],
        class_ordering=["a", "b", "c"],
        probabilities_required=True,
    )
    folds = pd.DataFrame({"sample_id": ["s1", "s2", "s3"], "fold": [0, 1, 2]})
    valid_oof = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3"],
            "fold": [0, 1, 2],
            "prob_a": [0.7, 0.1, 0.2],
            "prob_b": [0.2, 0.8, 0.3],
            "prob_c": [0.1, 0.1, 0.5],
        }
    )
    validate_oof_predictions(valid_oof, folds, problem)

    wrong_order = valid_oof[["sample_id", "fold", "prob_b", "prob_a", "prob_c"]]
    with pytest.raises(DataValidationError):
        validate_oof_predictions(wrong_order, folds, problem)

    incomplete = valid_oof.iloc[:2]
    with pytest.raises(DataValidationError):
        validate_oof_predictions(incomplete, folds, problem)

    bad_sums = valid_oof.copy()
    bad_sums["prob_a"] = 0.9
    with pytest.raises(DataValidationError):
        validate_oof_predictions(bad_sums, folds, problem)

    valid_test = pd.DataFrame(
        {
            "sample_id": ["t1", "t2"],
            "row_order": np.array([0, 1]),
            "prob_a": [0.5, 0.2],
            "prob_b": [0.3, 0.3],
            "prob_c": [0.2, 0.5],
        }
    )
    validate_test_predictions(valid_test, ["t1", "t2"], problem)
    with pytest.raises(DataValidationError):
        validate_test_predictions(valid_test, ["t1", "t2", "t3"], problem)
