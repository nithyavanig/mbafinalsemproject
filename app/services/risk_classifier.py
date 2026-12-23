from app.services.rulebook_loader import RulebookLoader


class RiskClassifier:

    def __init__(self, rules=None):

        self.rules = rules or RulebookLoader().load_rules()

    def classify(
        self,
        evidence: dict,
        domain_match: dict,
        historical_tier: str | None = None,
        confirmed_rule_ids: set[str] | None = None
    ):

        confirmed_rule_ids = confirmed_rule_ids or set()

        scores = {}

        for rule_id in ("R1", "R2", "R3", "R4", "R5", "R6"):

            item = evidence.get(rule_id, {})

            if (
                item.get("status") == "matched"
                and rule_id in confirmed_rule_ids
            ):
                scores[rule_id] = item["score"]
            else:
                scores[rule_id] = None

        mandatory = []

        for rule_id in self.rules["mandatory_overrides"]["tier_1"]:

            if scores.get(rule_id) == 3:
                mandatory.append(rule_id)

        confirmed_floor_matches = [
            item
            for item in domain_match.get("matches", [])
            if item["rule_id"] in confirmed_rule_ids
        ]

        floor = (
            min(item["tier"] for item in confirmed_floor_matches)
            if confirmed_floor_matches
            else None
        )

        composite = None
        calculated_tier = None

        if all(value is not None for value in scores.values()):

            tech_score = max(
                scores["R5"],
                scores["R6"]
            )

            weighted_scores = {
                "R1": scores["R1"],
                "R2": scores["R2"],
                "R3": scores["R3"],
                "R4": scores["R4"],
                "TECH": tech_score
            }

            composite = sum(
                weighted_scores[key] * weight
                for key, weight in self.rules["weights"].items()
            )

            if composite >= self.rules["thresholds"]["tier_1"]:
                calculated_tier = 1

            elif composite >= self.rules["thresholds"]["tier_2"]:
                calculated_tier = 2

            else:
                calculated_tier = 3

        if mandatory:
            tier = 1
            source = "mandatory_override"

        elif calculated_tier is not None:
            tier = calculated_tier
            source = "weighted_scoring"

        elif historical_tier in ("Tier 1", "Tier 2", "Tier 3"):
            tier = int(historical_tier[-1])
            source = "historical_retrieval"

        else:
            tier = None
            source = "insufficient_evidence"

        if tier is not None and floor is not None:
            tier = min(tier, floor)

        if floor is not None and tier is None:
            tier = floor
            source = "confirmed_domain_floor"

        missing_dimensions = [
            key
            for key, value in scores.items()
            if value is None
        ]

        requires_review = (
            bool(missing_dimensions)
            or bool(domain_match.get("matches"))
            or source == "historical_retrieval"
            or source == "insufficient_evidence"
        )

        return {
            "risk_tier": (
                f"Tier {tier}"
                if tier is not None
                else None
            ),
            "source": source,
            "composite_score": (
                round(composite, 3)
                if composite is not None
                else None
            ),
            "mandatory_overrides": mandatory,
            "domain_floor": floor,
            "dimension_scores": scores,
            "missing_dimensions": missing_dimensions,
            "requires_review": requires_review,
            "rulebook_version": self.rules["version"]
        }