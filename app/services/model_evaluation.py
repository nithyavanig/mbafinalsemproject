# This implementation performs:

# Historical data extraction.
# Feature preprocessing.
# Development/test splitting.
# Embedding generation.
# Cosine similarity retrieval.
# Similarity-weighted voting.
# Accuracy calculation.
# Latency measurement.
# Benchmark report generation.

import json
import logging
import time

from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.services.repository import UseCaseRepository
from app.services.featureengineering import (
    FeatureEngineeringService
)
from app.services.rule_evidence_extractor import (
    RuleEvidenceExtractor
)

from app.services.risk_classifier import (
    RiskClassifier
)

from app.services.hierarchical_predictor import (
    HierarchicalPredictor
)


logger = logging.getLogger(__name__)


TARGET_COLUMNS = [
    "domain",
    "sub_domain",
    "risk_tier"
]


class ModelEvaluationService:

    def __init__(self):

        self.repository = UseCaseRepository()

        self.models = settings.MODEL_EVALUATION_MODELS

        self.test_size = (
            settings.MODEL_EVALUATION_TEST_SIZE
        )

        self.random_state = (
            settings.MODEL_EVALUATION_RANDOM_STATE
        )

        self.top_k = settings.MODEL_EVALUATION_TOP_K

        self.output_dir = Path(
            "model_evaluation_reports"
        )
        self.evidence_extractor = RuleEvidenceExtractor()

        # self.domain_matcher = DomainRuleMatcher()

        self.risk_classifier = RiskClassifier()

        self.hierarchical_predictor = HierarchicalPredictor()

    def prepare_dataset(self):

        df = self.repository.fetch_usecases()

        feature_service = (
            FeatureEngineeringService.__new__(
                FeatureEngineeringService
            )
        )

        feature_service.validate_schema(df)

        df = feature_service.preprocess(df)

        # Remove records that cannot support
        # meaningful model evaluation.

        df = df[
            (df["name"] != "")
            & (df["purpose"] != "")
            & df["domain"].ne("")
            & df["sub_domain"].ne("")
            & df["risk_tier"].isin(
                ["Tier 1", "Tier 2", "Tier 3"]
            )
        ].copy()

        if len(df) < 10:

            raise ValueError(
                "At least 10 valid use cases "
                "are required for benchmarking"
            )

        # Prevent exact duplicate semantic text
        # from appearing in different splits.

        df["normalized_semantic_text"] = (
            df["semantic_text"]
            .str.casefold()
            .str.replace(
                r"\s+",
                " ",
                regex=True
            )
            .str.strip()
        )

        df = df.drop_duplicates(
            subset=["normalized_semantic_text"]
        )

        if len(df) < 10:

            raise ValueError(
                "Insufficient unique use cases "
                "after duplicate removal"
            )

        return df.reset_index(drop=True)

    def split_dataset(self, df):

        train_df, test_df = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=df["domain"]
            if df["domain"].value_counts().min() >= 2
            else None
        )

        logger.info(
            "Development records: %s | Test records: %s",
            len(train_df),
            len(test_df)
        )

        return (
            train_df.reset_index(drop=True),
            test_df.reset_index(drop=True)
        )

    @staticmethod
    def format_texts(model_name, texts, is_query=False):

        if "e5-" in model_name.lower():

            prefix = "query: " if is_query else "passage: "

            return [
                prefix + text
                for text in texts
            ]

        return texts
    
    @staticmethod
    def weighted_vote(labels, similarities):

        scores = {}

        for label, similarity in zip(
            labels,
            similarities
        ):

            # Negative similarities should not
            # contribute positive voting weight.

            weight = max(
                float(similarity),
                0.0
            )

            scores[label] = (
                scores.get(label, 0.0)
                + weight
            )

        if not scores:

            return None

        return max(
            scores,
            key=scores.get
        )

    def evaluate_model(
        self,
        model_name,
        train_df,
        test_df
    ):
        error_analysis = []

        logger.info(
            "Evaluating model: %s",
            model_name
        )

        model = SentenceTransformer(
            model_name
        )

        start_embedding = time.perf_counter()

        train_texts = self.format_texts(
            model_name,
            train_df["semantic_text"].tolist(),
            is_query=False
        )

        test_texts = self.format_texts(
            model_name,
            test_df["semantic_text"].tolist(),
            is_query=True
        )

        train_embeddings = model.encode(
            train_texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        test_embeddings = model.encode(
            test_texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        embedding_time = (
            time.perf_counter()
            - start_embedding
        )

        predictions = {
            column: []
            for column in TARGET_COLUMNS
        }

        actual_values = {
            column: test_df[column].tolist()
            for column in TARGET_COLUMNS
        }

        retrieval_times = []

        for test_embedding in test_embeddings:

            start_retrieval = time.perf_counter()

            similarities = cosine_similarity(
                [test_embedding],
                train_embeddings
            )[0]

            top_indices = np.argsort(
                similarities
            )[-self.top_k:][::-1]

            top_similarities = similarities[
                top_indices
            ]

            neighbors = train_df.iloc[
                top_indices
            ]

            hierarchical_result = (
                self.hierarchical_predictor.predict(
                    train_df,
                    similarities,
                    top_k=self.top_k
                )
            )

            test_record = test_df.iloc[
                len(predictions["domain"])
            ]

            name = test_record["name"]

            purpose = test_record["purpose"]

            predicted_domain = hierarchical_result["domain"]

            evidence = self.evidence_extractor.extract(
                name,
                purpose
            )

            domain_match = {"matches": []}

            risk_result = self.risk_classifier.classify(
                evidence=evidence,
                domain_match=domain_match,
                historical_tier=hierarchical_result["risk_tier"],
                confirmed_rule_ids=set()
            )

            predictions["domain"].append(
                predicted_domain
            )

            predictions["sub_domain"].append(
                hierarchical_result["sub_domain"]
            )

            predictions["risk_tier"].append(
                risk_result["risk_tier"]
            )

            retrieval_times.append(
                (
                    time.perf_counter()
                    - start_retrieval
                ) * 1000
            )

            actual_domain = test_record["domain"]
            actual_subdomain = test_record["sub_domain"]
            actual_risk_tier = test_record["risk_tier"]

            if (
                predicted_domain != actual_domain
                or hierarchical_result["sub_domain"] != actual_subdomain
                or risk_result["risk_tier"] != actual_risk_tier
            ):

                error_analysis.append({
                    "usecase_id": str(test_record["id"]),
                    "name": name,
                    "actual": {
                        "domain": actual_domain,
                        "sub_domain": actual_subdomain,
                        "risk_tier": actual_risk_tier
                    },
                    "predicted": {
                        "domain": predicted_domain,
                        "sub_domain": hierarchical_result["sub_domain"],
                        "risk_tier": risk_result["risk_tier"]
                    },
                    "risk_explanation": risk_result,
                    "retrieved_usecases": [
                        {
                            "usecase_id": str(row["id"]),
                            "similarity": float(similarity),
                            "domain": row["domain"],
                            "sub_domain": row["sub_domain"],
                            "risk_tier": row["risk_tier"]
                        }
                        for (_, row), similarity in zip(
                            neighbors.iterrows(),
                            top_similarities
                        )
                    ]
                })

        accuracy_metrics = {}
        

        for column in TARGET_COLUMNS:

            accuracy_metrics[
                f"{column}_accuracy"
            ] = round(
                accuracy_score(
                    actual_values[column],
                    predictions[column]
                ),
                4
            )

        return {
            "model": model_name,
            "embedding_dimension": (
                model.get_sentence_embedding_dimension()
            ),
            "development_records": len(train_df),
            "test_records": len(test_df),
            "top_k": self.top_k,
            "embedding_time_seconds": round(
                embedding_time,
                3
            ),
            "average_retrieval_latency_ms": round(
                float(np.mean(retrieval_times)),
                3
            ),
            "error_analysis": error_analysis,
            **accuracy_metrics
        }

    def save_report(self, report):

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            self.output_dir
            / "model_benchmark_report.json"
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        logger.info(
            "Benchmark report saved: %s",
            output_path
        )

    def run(self):

        logger.info(
            "Starting model benchmarking"
        )

        df = self.prepare_dataset()

        train_df, test_df = self.split_dataset(df)

        results = []

        for model_name in self.models:

            try:

                result = self.evaluate_model(
                    model_name,
                    train_df,
                    test_df
                )

                results.append(result)

            except Exception:

                logger.exception(
                    "Model evaluation failed: %s",
                    model_name
                )

                results.append({
                    "model": model_name,
                    "status": "failed"
                })

        report = {
            "dataset_size": len(df),
            "development_size": len(train_df),
            "test_size": len(test_df),
            "results": results
        }

        self.save_report(report)

        logger.info(
            "Model benchmarking completed"
        )

        return report