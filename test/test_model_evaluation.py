import numpy as np
import pandas as pd
import pytest

from unittest.mock import Mock

from app.services.model_evaluation import (
    ModelEvaluationService
)


@pytest.fixture
def evaluation_service():

    service = ModelEvaluationService.__new__(
        ModelEvaluationService
    )

    service.test_size = 0.20
    service.random_state = 42
    service.top_k = 5

    return service


def test_weighted_vote(evaluation_service):

    labels = [
        "Tier 1",
        "Tier 2",
        "Tier 1"
    ]

    similarities = [
        0.9,
        0.8,
        0.7
    ]

    result = evaluation_service.weighted_vote(
        labels,
        similarities
    )

    assert result == "Tier 1"


def test_negative_similarity(evaluation_service):

    result = evaluation_service.weighted_vote(
        ["Tier 1", "Tier 2"],
        [-0.5, 0.8]
    )

    assert result == "Tier 2"


def test_dataset_split(evaluation_service):

    df = pd.DataFrame({
        "semantic_text": [
            f"Use case {i}"
            for i in range(20)
        ],
        "domain": [
            "Financial Risk"
        ] * 10 + [
            "Compliance"
        ] * 10
    })

    train_df, test_df = (
        evaluation_service.split_dataset(df)
    )

    assert len(train_df) == 16

    assert len(test_df) == 4


def test_weighted_vote_empty(evaluation_service):

    result = evaluation_service.weighted_vote(
        [],
        []
    )

    assert result is None