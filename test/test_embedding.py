import numpy as np
import pytest

from unittest.mock import Mock

from app.services.embedding import EmbeddingService


@pytest.fixture
def embedding_service():

    model = Mock()

    model.get_sentence_embedding_dimension.return_value = 384

    model.encode.return_value = np.array(
        [
            [0.1] * 384,
            [0.2] * 384
        ],
        dtype=np.float32
    )

    repository = Mock()

    return EmbeddingService(
        repository=repository,
        model=model
    )


def test_hash_consistency(embedding_service):

    text_value = "Fraud Detection"

    first_hash = embedding_service.generate_hash(
        text_value
    )

    second_hash = embedding_service.generate_hash(
        text_value
    )

    assert first_hash == second_hash


def test_hash_changes_with_text(embedding_service):

    first_hash = embedding_service.generate_hash(
        "Fraud Detection"
    )

    second_hash = embedding_service.generate_hash(
        "AML Monitoring"
    )

    assert first_hash != second_hash


def test_embedding_dimension(embedding_service):

    vectors = embedding_service.generate_embeddings(
        [
            "Fraud Detection",
            "AML Monitoring"
        ]
    )

    assert vectors.shape == (2, 384)


def test_invalid_embedding_dimension():

    model = Mock()

    model.get_sentence_embedding_dimension.return_value = 768

    with pytest.raises(ValueError):

        EmbeddingService(
            repository=Mock(),
            model=model
        )


def test_non_finite_embeddings(embedding_service):

    embedding_service.model.encode.return_value = (
        np.full(
            (2, 384),
            np.nan,
            dtype=np.float32
        )
    )

    with pytest.raises(ValueError):

        embedding_service.generate_embeddings(
            ["Text 1", "Text 2"]
        )