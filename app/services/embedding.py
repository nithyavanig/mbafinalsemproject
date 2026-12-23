import hashlib
import logging

import numpy as np

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.services.repository import UseCaseRepository
from app.services.featureengineering import (
    FeatureEngineeringService
)


logger = logging.getLogger(__name__)


class EmbeddingService:

    def __init__(
        self,
        repository=None,
        model=None
    ):

        self.repository = (
            repository or UseCaseRepository()
        )

        self.model_name = settings.EMBEDDING_MODEL

        self.batch_size = settings.EMBEDDING_BATCH_SIZE

        if self.batch_size <= 0:
            raise ValueError(
                "EMBEDDING_BATCH_SIZE must be positive"
            )

        self.model = (
            model
            if model is not None
            else SentenceTransformer(self.model_name)
        )

        dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        if dimension != settings.EMBEDDING_DIMENSION:

            raise ValueError(
                f"Embedding dimension mismatch: "
                f"expected {settings.EMBEDDING_DIMENSION}, "
                f"received {dimension}"
            )

    @staticmethod
    def generate_hash(text_value):

        return hashlib.sha256(
            text_value.encode("utf-8")
        ).hexdigest()

    def prepare_data(self):

        df = self.repository.fetch_usecases()

        feature_service = (
            FeatureEngineeringService.__new__(
                FeatureEngineeringService
            )
        )

        feature_service.validate_schema(df)

        processed_df = feature_service.preprocess(df)

        # Do not embed records without meaningful
        # name or purpose information.

        valid_records = processed_df[
            (processed_df["name"] != "")
            & (processed_df["purpose"] != "")
            & processed_df["id"].notna()
        ].copy()

        if valid_records.empty:

            raise ValueError(
                "No valid use cases available "
                "for embedding generation"
            )

        valid_records["usecase_id"] = (
            valid_records["id"].astype(str)
        )

        if valid_records["usecase_id"].duplicated().any():

            raise ValueError(
                "Duplicate use case IDs detected"
            )

        valid_records["text_hash"] = (
            valid_records["semantic_text"]
            .apply(self.generate_hash)
        )

        return valid_records

    def generate_embeddings(self, texts):

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        if vectors.ndim != 2:

            raise ValueError(
                "Unexpected embedding output shape"
            )

        if vectors.shape[1] != settings.EMBEDDING_DIMENSION:

            raise ValueError(
                "Generated embeddings have "
                "an unexpected dimension"
            )

        if not np.isfinite(vectors).all():

            raise ValueError(
                "Generated embeddings contain "
                "non-finite values"
            )

        return vectors

    def run(self):

        logger.info(
            "Starting embedding generation"
        )

        df = self.prepare_data()

        self.repository.initialize_embedding_table()

        existing_hashes = (
            self.repository.fetch_existing_hashes()
        )

        records_to_process = []

        skipped = 0

        for row in df.itertuples(index=False):

            existing = existing_hashes.get(
                row.usecase_id
            )

            if existing == (
                row.text_hash,
                self.model_name
            ):

                skipped += 1
                continue

            records_to_process.append({
                "usecase_id": row.usecase_id,
                "semantic_text": row.semantic_text,
                "text_hash": row.text_hash,
                "model_name": self.model_name
            })

        total = len(records_to_process)

        logger.info(
            "Records requiring embeddings: %s",
            total
        )

        processed = 0

        for start in range(
            0,
            total,
            self.batch_size
        ):

            batch = records_to_process[
                start:start + self.batch_size
            ]

            texts = [
                record["semantic_text"]
                for record in batch
            ]

            try:

                vectors = self.generate_embeddings(
                    texts
                )

                if len(vectors) != len(batch):

                    raise ValueError(
                        "Embedding count does not "
                        "match input count"
                    )

                database_records = []

                for record, vector in zip(
                    batch,
                    vectors
                ):

                    database_records.append({
                        **record,
                        "embedding": (
                            "["
                            + ",".join(
                                str(float(value))
                                for value in vector
                            )
                            + "]"
                        )
                    })

                self.repository.save_embeddings(
                    database_records
                )

                processed += len(batch)

                logger.info(
                    "Stored %s/%s embeddings",
                    processed,
                    total
                )

            except Exception:

                logger.exception(
                    "Embedding batch failed "
                    "at offset %s",
                    start
                )

                raise

        summary = {
            "total_valid_records": len(df),
            "embeddings_created_or_updated": processed,
            "unchanged_records_skipped": skipped,
            "model": self.model_name,
            "embedding_dimension": (
                settings.EMBEDDING_DIMENSION
            )
        }

        logger.info(
            "Embedding generation completed: %s",
            summary
        )

        return summary