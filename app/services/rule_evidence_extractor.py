import re
from collections import defaultdict

from app.services.rulebook_loader import RulebookLoader


RISK_DIMENSIONS = ("R1", "R2", "R3", "R4", "R5", "R6")


class RuleEvidenceExtractor:

    def __init__(self, rules=None):
        self.rules = rules or RulebookLoader().load_rules()
        self.compiled_rules = []

        for rule in self.rules["evidence_rules"]:
            if rule["id"] not in RISK_DIMENSIONS:
                raise ValueError(f"Unknown rule: {rule['id']}")

            if rule["score"] not in (1, 2, 3):
                raise ValueError("Invalid rule score")

            for pattern in rule["patterns"]:
                self.compiled_rules.append(
                    (
                        rule["id"],
                        rule["score"],
                        re.compile(pattern, re.IGNORECASE)
                    )
                )

    def extract(self, name: str, purpose: str) -> dict:

        text = f"{name or ''}\n{purpose or ''}"

        evidence = defaultdict(list)

        for rule_id, score, pattern in self.compiled_rules:

            for match in pattern.finditer(text):

                evidence[rule_id].append({
                    "score": score,
                    "matched_text": match.group(0),
                    "rule_id": rule_id
                })

        results = {}

        for rule_id in RISK_DIMENSIONS:

            matches = evidence.get(rule_id, [])

            observed_scores = {
                item["score"]
                for item in matches
            }

            if not matches:
                status = "unknown"
                score = None

            elif len(observed_scores) > 1:
                status = "conflicting"
                score = None

            else:
                status = "matched"
                score = matches[0]["score"]

            results[rule_id] = {
                "status": status,
                "score": score,
                "evidence": matches
            }

        return results




## How this works 
# matcher = DomainRuleMatcher()

# result = matcher.match(
#     name="SAR Filing Automation",
#     purpose="Prepare statutory SAR filings",
#     domain="Compliance & Financial Crime"
# )

# print(result)