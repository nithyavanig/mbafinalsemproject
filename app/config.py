import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class Settings:
    DATABASE_URL = os.getenv("DATABASE_URL", "")

    USECASE_TABLE = os.getenv(
        "USECASE_TABLE",
        "usecases"
    )

    EDA_OUTPUT_DIR = Path(
        os.getenv("EDA_OUTPUT_DIR", "eda_reports")
    )

    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    EMBEDDING_BATCH_SIZE = int(
        os.getenv("EMBEDDING_BATCH_SIZE", "64")
    )

    EMBEDDING_DIMENSION = int(
        os.getenv("EMBEDDING_DIMENSION", "384")
    )
    MODEL_EVALUATION_MODELS = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-small-en-v1.5",
        "intfloat/e5-base-v2"
    ]

    MODEL_EVALUATION_TEST_SIZE = 0.20

    MODEL_EVALUATION_RANDOM_STATE = 42

    MODEL_EVALUATION_TOP_K = 5

    from pathlib import Path

    RISK_RULEBOOK_PATH = Path(
        os.getenv(
            "RISK_RULEBOOK_PATH",
            "app/rules/EnterpriseBanking_Risk_Tier_Rulebook.pdf"
        )
    )

    RISK_RULES_JSON_PATH = Path(
        os.getenv(
            "RISK_RULES_JSON_PATH",
            "app/rules/risk_rules.json"
        )
    )


settings = Settings()