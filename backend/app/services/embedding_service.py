"""Reusable, local LangChain embedding adapter."""
import logging
from functools import cached_property
from math import hypot, isfinite

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import Settings

DIMENSION = 384
# Keep the default vector space reproducible across fresh downloads.
REVISIONS = {"sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}
logger = logging.getLogger(__name__)


class EmbeddingService(Embeddings):
    """Load the CPU encoder only when the first vector is needed."""

    def __init__(self, settings: Settings, *, download: bool = False) -> None:
        self.settings = settings
        self.download = download

    @cached_property
    def model(self) -> HuggingFaceEmbeddings:
        """Only the synthetic smoke test may opt into network downloads."""
        logger.info("Loading embedding model on %s", self.settings.embedding_device)
        return HuggingFaceEmbeddings(
            model_name=self.settings.embedding_model,
            model_kwargs={"device": self.settings.embedding_device,
                          "revision": REVISIONS.get(self.settings.embedding_model),
                          "local_files_only": not self.download},
            encode_kwargs={"batch_size": self.settings.embedding_batch_size,
                           "normalize_embeddings": self.settings.normalize_embeddings},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Validate a batch before and after encoding, without logging text."""
        if not texts or any(not t.strip() for t in texts):
            raise ValueError("Expected nonempty texts")
        try:
            vectors = self.model.embed_documents(texts)
        except Exception as exc:
            logger.error("Local encoding failed (%s). Check model cache and device.", type(exc).__name__)
            raise RuntimeError("Embedding unavailable") from None
        if len(vectors) != len(texts):
            raise ValueError("Wrong vector count")
        for vector in vectors:
            norm = hypot(*vector)
            if len(vector) != DIMENSION or not isfinite(norm) or norm == 0:
                raise ValueError("Invalid embedding")
            if self.settings.normalize_embeddings and abs(norm - 1) > 1e-4:
                raise ValueError("Expected a unit vector")
        return vectors

    def embed_text(self, text: str) -> list[float]:
        """Encode a single document."""
        return self.embed_documents([text])[0]

    def embed_query(self, text: str) -> list[float]:
        """MiniLM uses the same symmetric encoder on both sides."""
        return self.embed_text(text)

