import pandas as pd
import pytest

from app.services.featureengineering import (
    FeatureEngineeringService
)


@pytest.fixture
def service():

    return FeatureEngineeringService.__new__(
        FeatureEngineeringService
    )


@pytest.fixture
def sample_data():

    return pd.DataFrame({
        "id": [1, 2],
        "name": [
            "Fraud Detection",
            "AML Monitoring"
        ],
        "purpose": [
            "Detect suspicious transactions",
            "Monitor money laundering activity"
        ],
        "description": [
            "Identify potentially fraudulent transactions",
            "Detect unusual transaction patterns"
        ],
        "domain": [
            "Compliance & Financial Crime",
            "Compliance & Financial Crime"
        ],
        "sub_domain": [
            "Fraud Detection",
            "AML Monitoring"
        ],
        "risk_tier": [
            "1",
            "Tier 2"
        ]
    })


def test_schema_validation(service, sample_data):

    service.validate_schema(sample_data)


def test_missing_column(service, sample_data):

    df = sample_data.drop(columns=["purpose"])

    with pytest.raises(ValueError):

        service.validate_schema(df)


def test_risk_tier_normalization(service):

    assert (
        service.normalize_risk_tier("1")
        == "Tier 1"
    )

    assert (
        service.normalize_risk_tier("tier 2")
        == "Tier 2"
    )


def test_semantic_text_creation(
    service,
    sample_data
):

    processed = service.preprocess(sample_data)

    assert "semantic_text" in processed.columns

    assert (
        "Fraud Detection"
        in processed.iloc[0]["semantic_text"]
    )

    assert (
        "Detect suspicious transactions"
        in processed.iloc[0]["semantic_text"]
    )


def test_invalid_risk_tier(
    service,
    sample_data
):

    df = sample_data.copy()

    df.loc[0, "risk_tier"] = "Tier 5"

    processed = service.preprocess(df)

    metrics = service.analyze_governance(
        processed
    )

    assert metrics["invalid_risk_tiers"] == 1


def test_duplicate_semantic_text(
    service,
    sample_data
):

    df = pd.concat(
        [
            sample_data,
            sample_data.iloc[[0]]
        ],
        ignore_index=True
    )

    processed = service.preprocess(df)

    metrics = service.analyze_semantic_readiness(
        processed
    )

    assert (
        metrics["duplicate_semantic_texts"]
        == 1
    )