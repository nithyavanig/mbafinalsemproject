# It performs:

# Schema validation
# Missing-value analysis
# Duplicate detection
# Text normalization
# Semantic text preparation
# Governance validation
# Distribution analysis
# Semantic readiness analysis
# EDA visualization
# JSON report generation

import json
import logging
import re

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from app.config import settings
from app.services.repository import UseCaseRepository


logger = logging.getLogger(__name__)


REQUIRED_COLUMNS = {
    "id",
    "name",
    "purpose",
    "description",
    "domain",
    "sub_domain",
    "risk_tier"
}

VALID_RISK_TIERS = {
    "Tier 1",
    "Tier 2",
    "Tier 3"
}

TEXT_COLUMNS = [
    "name",
    "purpose",
    "description",
    "domain",
    "sub_domain"
]


class FeatureEngineeringService:

    def __init__(self):

        self.repository = UseCaseRepository()

        self.output_dir = settings.EDA_OUTPUT_DIR

    @staticmethod
    def normalize_text(value):

        if pd.isna(value):
            return ""

        value = str(value)

        value = re.sub(
            r"\s+",
            " ",
            value
        )

        return value.strip()

    @staticmethod
    def normalize_risk_tier(value):

        if pd.isna(value):
            return ""

        normalized = str(value).strip().lower()

        mapping = {
            "1": "Tier 1",
            "2": "Tier 2",
            "3": "Tier 3",
            "tier 1": "Tier 1",
            "tier 2": "Tier 2",
            "tier 3": "Tier 3"
        }

        return mapping.get(
            normalized,
            str(value).strip()
        )

    def validate_schema(self, df):

        missing_columns = REQUIRED_COLUMNS - set(df.columns)

        if missing_columns:

            raise ValueError(
                "Missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        if df.empty:

            raise ValueError(
                "No historical use cases available"
            )

    def analyze_data_quality(self, df):

        missing_values = {}

        for column in REQUIRED_COLUMNS:

            if column in TEXT_COLUMNS or column == "risk_tier":

                missing_values[column] = int(
                    (
                        df[column].isna()
                        | (
                            df[column]
                            .astype("string")
                            .str.strip()
                            .eq("")
                            .fillna(False)
                        )
                    ).sum()
                )

            else:

                missing_values[column] = int(
                    df[column].isna().sum()
                )

        duplicate_ids = int(
            df["id"].duplicated().sum()
        )

        duplicate_names = int(
            df["name"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.casefold()
            .duplicated()
            .sum()
        )

        return {
            "total_records": len(df),
            "missing_values": missing_values,
            "duplicate_ids": duplicate_ids,
            "duplicate_names": duplicate_names
        }

    def preprocess(self, df):

        df = df.copy()

        for column in TEXT_COLUMNS:

            df[column] = df[column].apply(
                self.normalize_text
            )

        df["risk_tier"] = df["risk_tier"].apply(
            self.normalize_risk_tier
        )

        df["name_length"] = df["name"].str.len()

        df["purpose_length"] = df["purpose"].str.len()

        df["description_length"] = (
            df["description"].str.len()
        )

        df["purpose_word_count"] = (
            df["purpose"]
            .str.split()
            .str.len()
        )

        df["description_word_count"] = (
            df["description"]
            .str.split()
            .str.len()
        )

        # Semantic representation for the embedding phase.
        # Risk tier is retained as metadata rather than
        # being used as an input to predict itself.

        df["semantic_text"] = (
            "Use Case: " + df["name"]
            + "\nPurpose: " + df["purpose"]
        )

        df["semantic_text_length"] = (
            df["semantic_text"].str.len()
        )

        df["semantic_word_count"] = (
            df["semantic_text"]
            .str.split()
            .str.len()
        )

        return df

    def analyze_governance(self, df):

        invalid_risk_tiers = int(
            (~df["risk_tier"].isin(VALID_RISK_TIERS)).sum()
        )

        missing_domains = int(
            df["domain"].eq("").sum()
        )

        missing_subdomains = int(
            df["sub_domain"].eq("").sum()
        )

        domain_subdomain_pairs = (
            df.loc[
                (df["domain"] != "")
                & (df["sub_domain"] != ""),
                ["domain", "sub_domain"]
            ]
            .drop_duplicates()
        )

        subdomain_domain_counts = (
            domain_subdomain_pairs
            .groupby("sub_domain")["domain"]
            .nunique()
        )

        ambiguous_subdomains = (
            subdomain_domain_counts[
                subdomain_domain_counts > 1
            ]
            .index
            .tolist()
        )

        return {
            "invalid_risk_tiers": invalid_risk_tiers,
            "missing_domains": missing_domains,
            "missing_subdomains": missing_subdomains,
            "unique_domain_subdomain_pairs": len(
                domain_subdomain_pairs
            ),
            "subdomains_in_multiple_domains": (
                ambiguous_subdomains
            )
        }

    def analyze_distributions(self, df):

        domain_distribution = (
            df["domain"]
            .value_counts()
            .to_dict()
        )

        subdomain_distribution = (
            df["sub_domain"]
            .value_counts()
            .to_dict()
        )

        risk_distribution = (
            df["risk_tier"]
            .value_counts()
            .to_dict()
        )

        return {
            "domain_distribution": domain_distribution,
            "subdomain_distribution": subdomain_distribution,
            "risk_tier_distribution": risk_distribution
        }

    def analyze_semantic_readiness(self, df):

        texts = df["semantic_text"]

        normalized_texts = (
            texts
            .str.casefold()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        duplicate_semantic_texts = int(
            normalized_texts.duplicated().sum()
        )

        tokens = []

        for text_value in texts:

            tokens.extend(
                re.findall(
                    r"\b\w+\b",
                    text_value.casefold()
                )
            )

        vocabulary_size = len(set(tokens))

        total_tokens = len(tokens)

        lexical_diversity = (
            vocabulary_size / total_tokens
            if total_tokens > 0
            else 0
        )

        return {
            "average_semantic_text_length": round(
                float(df["semantic_text_length"].mean()),
                2
            ),
            "average_semantic_word_count": round(
                float(df["semantic_word_count"].mean()),
                2
            ),
            "min_semantic_word_count": int(
                df["semantic_word_count"].min()
            ),
            "max_semantic_word_count": int(
                df["semantic_word_count"].max()
            ),
            "duplicate_semantic_texts": (
                duplicate_semantic_texts
            ),
            "vocabulary_size": vocabulary_size,
            "lexical_diversity": round(
                lexical_diversity,
                4
            )
        }

    def generate_charts(self, df):

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        columns = [
            ("domain", "Domain Distribution"),
            ("sub_domain", "Sub-Domain Distribution"),
            ("risk_tier", "Risk-Tier Distribution")
        ]

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(20, 6)
        )

        for axis, (column, title) in zip(
            axes,
            columns
        ):

            counts = (
                df[column]
                .value_counts()
            )

            axis.bar(
                counts.index,
                counts.values
            )

            axis.set_title(title)

            axis.set_ylabel("Count")

            axis.tick_params(
                axis="x",
                labelrotation=45
            )

            for label in axis.get_xticklabels():

                label.set_ha("right")

        fig.tight_layout()

        output_path = (
            self.output_dir
            / "usecase_distributions.png"
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        logger.info(
            "EDA charts generated: %s",
            output_path
        )

    def save_report(self, report):

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        report_path = (
            self.output_dir
            / "eda_report.json"
        )

        with report_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        logger.info(
            "EDA report generated: %s",
            report_path
        )

    def run(self):

        logger.info(
            "Starting feature engineering and EDA"
        )

        df = self.repository.fetch_usecases()
        df = df.rename(columns={
            "usecaseID": "id",
            "sub domain": "sub_domain",
            "risk tier": "risk_tier",
        })

        self.validate_schema(df)

        quality_metrics = (
            self.analyze_data_quality(df)
        )

        processed_df = self.preprocess(df)

        governance_metrics = (
            self.analyze_governance(processed_df)
        )

        distribution_metrics = (
            self.analyze_distributions(processed_df)
        )

        semantic_metrics = (
            self.analyze_semantic_readiness(
                processed_df
            )
        )

        report = {
            "data_quality": quality_metrics,
            "governance": governance_metrics,
            "distributions": distribution_metrics,
            "semantic_readiness": semantic_metrics
        }

        self.save_report(report)

        try:

            self.generate_charts(processed_df)

        except (OSError, ValueError, RuntimeError):

            logger.exception(
                "Chart generation failed"
            )

        logger.info(
            "Feature engineering and EDA completed"
        )

        return processed_df, report