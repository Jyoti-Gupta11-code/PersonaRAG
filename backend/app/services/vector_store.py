"""Persistent Chroma collection with explicit compatibility checks."""
import logging
from hashlib import sha256

import chromadb
from chromadb.config import Settings as ClientSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.services.embedding_service import DIMENSION, EmbeddingService

logger = logging.getLogger(__name__)


class VectorStore:
    """Use public Chroma APIs for configuration and LangChain for writes/search."""

    def __init__(self, settings: Settings, encoder: Embeddings | None = None,
                 *, create: bool = True) -> None:
        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_db_path), settings=ClientSettings(anonymized_telemetry=False)
        )
        name = settings.chroma_collection_name
        signature = {
            "model": settings.embedding_model,
            "normalized": settings.normalize_embeddings,
            "dimension": DIMENSION,
            "schema_version": 1,
            "root": sha256(str(settings.knowledge_base_path).encode()).hexdigest(),
        }
        if create and name not in [item.name for item in self.client.list_collections()]:
            self.client.create_collection(name, metadata=signature, embedding_function=None,
                                          configuration={"hnsw": {"space": "cosine"}})
        self.collection = self.client.get_collection(name, embedding_function=None)
        self.metric = self.collection.configuration["hnsw"]["space"]
        if self.metric != "cosine" or self.collection.metadata != signature:
            logger.error("Incompatible index. Build a fresh collection with a new name.")
            raise ValueError("Incompatible index")
        self.db = Chroma(client=self.client, collection_name=name,
                         embedding_function=encoder or EmbeddingService(settings),
                         create_collection_if_not_exists=False)

    def records(self) -> dict[str, dict]:
        """Fetch IDs and metadata only for a small personal corpus."""
        data = self.db.get(include=["metadatas"])
        return dict(zip(data["ids"], data["metadatas"], strict=True))

    def record_ids(self) -> set[str]:
        """Read only IDs for snapshot freshness checks."""
        return set(self.db.get(include=[])["ids"])

    def add(self, documents: list[Document], ids: list[str]) -> None:
        """Embed and upsert one batch."""
        self.db.add_documents(documents=documents, ids=ids)

    def remove(self, ids: list[str]) -> None:
        """Delete only explicitly identified obsolete IDs."""
        self.db.delete(ids=ids)

    def count(self) -> int:
        """Count persisted rows."""
        return self.collection.count()

    def dimension(self) -> int:
        """Measure a stored vector without displaying it."""
        sample = self.db.get(limit=1, include=["embeddings"])
        return len(sample["embeddings"][0]) if sample["ids"] else 0

    def search(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        """Return raw cosine distances in ascending order."""
        return self.db.similarity_search_with_score(query, k=k)
