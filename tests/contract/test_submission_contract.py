from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_engine.core.config import CompetitionConfig, DatasetInputConfig, SubmissionContractConfig
from ml_engine.core.enums import DataModality, MetricDirection, TaskType
from ml_engine.core.exceptions import SubmissionValidationError
from ml_engine.problem.spec import ProblemSpec
from ml_engine.submission.validator import validate_submission_dataframe


@pytest.mark.contract
def test_submission_validator_contract_checks() -> None:
    comp = CompetitionConfig(
        competition_id="sub_contract",
        task_type=TaskType.BINARY,
        modality=DataModality.TABULAR,
        id_column="id",
        target_columns=["target"],
        class_labels=["0", "1"],
        metric="roc_auc",
        dataset=DatasetInputConfig(train_path="train.csv", test_path="test.csv"),
        submission=SubmissionContractConfig(id_column="id", target_columns=["target"], probabilities=True),
    )
    problem = ProblemSpec(
        competition_id="sub_contract",
        task_type=TaskType.BINARY,
        modality=DataModality.TABULAR,
        metric="roc_auc",
        metric_direction=MetricDirection.MAXIMIZE,
        id_column="id",
        feature_columns=["x"],
        target_columns=["target"],
        class_ordering=["0", "1"],
        probabilities_required=True,
    )
    sample_sub = pd.DataFrame({"id": ["T1", "T2", "T3"], "target": [0.0, 0.0, 0.0]})
    good = pd.DataFrame({"id": ["T1", "T2", "T3"], "target": [0.1, 0.5, 0.9]})
    rep = validate_submission_dataframe(
        "SUB_OK", good, comp, problem, ["T1", "T2", "T3"], sample_sub, strict=True
    )
    assert rep.is_valid is True

    reordered = pd.DataFrame({"id": ["T2", "T1", "T3"], "target": [0.5, 0.1, 0.9]})
    with pytest.raises(SubmissionValidationError):
        validate_submission_dataframe(
            "SUB_BAD_ORDER", reordered, comp, problem, ["T1", "T2", "T3"], sample_sub, strict=True
        )

    out_of_bounds = pd.DataFrame({"id": ["T1", "T2", "T3"], "target": [0.1, 1.4, 0.9]})
    with pytest.raises(SubmissionValidationError):
        validate_submission_dataframe(
            "SUB_OOB", out_of_bounds, comp, problem, ["T1", "T2", "T3"], sample_sub, strict=True
        )

    with_nan = pd.DataFrame({"id": ["T1", "T2", "T3"], "target": [0.1, np.nan, 0.9]})
    with pytest.raises(SubmissionValidationError):
        validate_submission_dataframe(
            "SUB_NAN", with_nan, comp, problem, ["T1", "T2", "T3"], sample_sub, strict=True
        )
