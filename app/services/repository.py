import logging

import pandas as pd

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql import quoted_name
from sqlalchemy import MetaData, Table, select
from sqlalchemy import text
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy import (
    Column,
    String,
    Text,
    DateTime,
    func
)

from app.config import settings


logger = logging.getLogger(__name__)


class UseCaseRepository:

    def __init__(self, engine: Engine | None = None):

        if engine is not None:
            self.engine = engine
            return

        if not settings.DATABASE_URL:
            raise ValueError(
                "DATABASE_URL is not configured"
            )

        self.engine = create_engine(
            settings.DATABASE_URL,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
            pool_timeout=30,
            connect_args={
                "connect_timeout": 10
            }
        )

    def fetch_usecases(self) -> pd.DataFrame:

        try:
            metadata = MetaData()

            table_name = settings.USECASE_TABLE

            if "." in table_name:
                schema, name = table_name.split(".", 1)
            else:
                schema, name = None, table_name

            table = Table(
                quoted_name(name, True),
                metadata,
                schema=schema,
                autoload_with=self.engine
            )

            query = select(table)

            with self.engine.connect() as connection:

                dataframe = pd.read_sql(
                    query,
                    connection
                )
                dataframe = dataframe.rename(columns={
                    "usecaseID": "id",
                    "sub domain": "sub_domain",
                    "risk tier": "risk_tier",
                })

            logger.info(
                "Successfully retrieved %s use cases",
                len(dataframe)
            )

            return dataframe

        except SQLAlchemyError:
            logger.exception(
                "Failed to retrieve use cases from PostgreSQL"
            )
            raise

    def initialize_embedding_table(self):

        with self.engine.begin() as connection:

            connection.execute(
                text("CREATE EXTENSION IF NOT EXISTS vector")
            )

            connection.execute(
                text("""
                    CREATE TABLE IF NOT EXISTS usecase_embeddings (
                        usecase_id TEXT PRIMARY KEY,
                        semantic_text TEXT NOT NULL,
                        embedding vector(384) NOT NULL,
                        text_hash VARCHAR(64) NOT NULL,
                        model_name TEXT NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT NOW(),
                        updated_at TIMESTAMPTZ DEFAULT NOW()
                    )
                """)
            )


    def fetch_existing_hashes(self):

        query = text("""
            SELECT
                usecase_id,
                text_hash,
                model_name
            FROM usecase_embeddings
        """)

        with self.engine.connect() as connection:

            rows = connection.execute(query).mappings()

            return {
                row["usecase_id"]: (
                    row["text_hash"],
                    row["model_name"]
                )
                for row in rows
            }


    def save_embeddings(self, records):

        if not records:
            return

        query = text("""
            INSERT INTO usecase_embeddings (
                usecase_id,
                semantic_text,
                embedding,
                text_hash,
                model_name
            )
            VALUES (
                :usecase_id,
                :semantic_text,
                CAST(:embedding AS vector),
                :text_hash,
                :model_name
            )
            ON CONFLICT (usecase_id)
            DO UPDATE SET
                semantic_text = EXCLUDED.semantic_text,
                embedding = EXCLUDED.embedding,
                text_hash = EXCLUDED.text_hash,
                model_name = EXCLUDED.model_name,
                updated_at = NOW()
        """)

        with self.engine.begin() as connection:

            connection.execute(
                query,
                records
            )