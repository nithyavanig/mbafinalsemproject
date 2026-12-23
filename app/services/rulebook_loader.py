import json
import logging

from pathlib import Path

import pymupdf

from app.config import settings


logger = logging.getLogger(__name__)

# Important limitations of this first rule configuration:

# It covers representative R1–R6 and D1–D5 triggers, not every possible expression.
# It does not automatically establish that a condition is absent.
# A generic reference to AI, AML, or fraud does not automatically trigger Tier 1.
# The conditional D2 restriction on Tier 3 requires explicit customer-data and regulatory-dependency evidence.
# R5 and R6 are extracted separately. Their combined weighted score is defined in the classifier below.

class RulebookLoader:

    def __init__(self):

        self.pdf_path = settings.RISK_RULEBOOK_PATH

        self.json_path = settings.RISK_RULES_JSON_PATH

    def extract_pdf_text(self):

        if not self.pdf_path.is_file():

            raise FileNotFoundError(
                f"Risk rulebook not found: {self.pdf_path}"
            )

        try:

            with pymupdf.open(self.pdf_path) as document:

                if document.is_encrypted:
                    raise ValueError(
                        "Encrypted rulebook is not supported"
                    )

                text = "\n".join(
                    page.get_text()
                    for page in document
                )

            if not text.strip():

                raise ValueError(
                    "Risk rulebook contains no extractable text"
                )

            logger.info(
                "Risk rulebook extracted successfully"
            )

            return text

        except (OSError, RuntimeError, ValueError):

            logger.exception(
                "Failed to extract risk rulebook"
            )

            raise

    def load_rules(self):

        if not self.json_path.is_file():

            raise FileNotFoundError(
                f"Approved risk rules not found: {self.json_path}"
            )

        try:

            with self.json_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                rules = json.load(file)

            required_keys = {
                "version",
                "weights",
                "thresholds",
                "mandatory_overrides",
                "domain_floors"
            }

            missing = required_keys - set(rules)

            if missing:

                raise ValueError(
                    f"Missing rulebook configuration: "
                    f"{sorted(missing)}"
                )

            return rules

        except (OSError, json.JSONDecodeError, ValueError):

            logger.exception(
                "Failed to load approved risk rules"
            )

            raise