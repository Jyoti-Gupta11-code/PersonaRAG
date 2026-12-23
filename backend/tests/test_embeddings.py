"""Offline checks of the adapter and configuration."""
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.services.embedding_service import EmbeddingService


@pytest.mark.parametrize("options", [
    {"embedding_model": " "}, {"embedding_device": "gpu"},
    {"embedding_batch_size": 0}, {"normalize_embeddings": "maybe"},
    {"chroma_collection_name": "a..b"}, {"chroma_collection_name": "127.0.0.1"},
])
def test_invalid_config(options):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **options)


def test_embedding_adapter():
    with patch("app.services.embedding_service.HuggingFaceEmbeddings") as factory:
        service = EmbeddingService(Settings(_env_file=None))
        for texts in ([], [" "], ["valid", ""]):
            with pytest.raises(ValueError):
                service.embed_documents(texts)
        factory.assert_not_called()
        unit = [1.0] + [0.0] * 383
        model = factory.return_value
        model.embed_documents.side_effect = [[unit, unit], [unit], [[1.0]], []]
        assert service.embed_documents(["a", "b"]) == [unit, unit]
        assert len(service.embed_query("a")) == 384
        factory.assert_called_once()
        for _ in range(2):
            with pytest.raises(ValueError):
                service.embed_text("invalid output")
