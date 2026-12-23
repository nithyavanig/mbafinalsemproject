# python -m pytest test/test_risk_classifier.py -v

from app.services.risk_classifier import RiskClassifier


RULES = {
    "version": "1.1",
    "weights": {
        "R1": 0.30,
        "R2": 0.25,
        "R3": 0.20,
        "R4": 0.15,
        "TECH": 0.10
    },
    "thresholds": {
        "tier_1": 2.40,
        "tier_2": 1.60
    },
    "mandatory_overrides": {
        "tier_1": ["R1", "R2", "R4"]
    }
}


def make_evidence(scores):

    return {
        key: {
            "status": "matched",
            "score": value
        }
        for key, value in scores.items()
    }


def test_mandatory_override():

    classifier = RiskClassifier(RULES)

    evidence = make_evidence({
        "R1": 3,
        "R2": 1,
        "R3": 1,
        "R4": 1,
        "R5": 1,
        "R6": 1
    })

    result = classifier.classify(
        evidence=evidence,
        domain_match={"matches": []},
        historical_tier="Tier 3",
        confirmed_rule_ids={"R1"}
    )

    assert result["risk_tier"] == "Tier 1"


def test_weighted_scoring():

    classifier = RiskClassifier(RULES)

    evidence = make_evidence({
        "R1": 2,
        "R2": 2,
        "R3": 2,
        "R4": 2,
        "R5": 2,
        "R6": 2
    })

    result = classifier.classify(
        evidence=evidence,
        domain_match={"matches": []},
        historical_tier="Tier 3",
        confirmed_rule_ids={
            "R1", "R2", "R3",
            "R4", "R5", "R6"
        }
    )

    assert result["risk_tier"] == "Tier 2"
    assert result["composite_score"] == 2.0


def test_historical_fallback():

    classifier = RiskClassifier(RULES)

    result = classifier.classify(
        evidence={},
        domain_match={"matches": []},
        historical_tier="Tier 2"
    )

    assert result["risk_tier"] == "Tier 2"
    assert result["requires_review"] is True