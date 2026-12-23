"""Incremental synchronization for one local writer."""
import json
import logging
from hashlib import sha256
from itertools import batched

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.services.document_processor import process_documents
from app.services.embedding_service import DIMENSION
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


def position(metadata: dict) -> tuple[str, int, int]:
    """Stable logical location, separate from the text fingerprint."""
    return metadata["source"], metadata.get("page_number", 0), metadata["chunk_index"]


def chunk_id(doc: Document) -> str:
    """Hash an unambiguous serialization of the location and exact text."""
    key = json.dumps([*position(doc.metadata), doc.page_content], ensure_ascii=False)
    return sha256(key.encode("utf-8")).hexdigest()


def index_knowledge_base(settings: Settings, encoder: Embeddings | None = None) -> dict:
    """Reconcile a complete snapshot. Postpone deletes until all writes succeed."""
    result = process_documents(settings)
    if result.failed or result.skipped or not result.chunks:
        logger.error("Unsafe snapshot: %d failed, %d skipped, %d chunks. Index unchanged.",
                     result.failed, result.skipped, len(result.chunks))
        raise ValueError("Incomplete or empty input")

    current = {chunk_id(doc): doc for doc in result.chunks}
    if len(current) != len(result.chunks):
        raise ValueError("Repeated chunk identity")
    store = VectorStore(settings, encoder)
    old = store.records()
    locations = {position(meta) for meta in old.values()}
    pending = sorted(current.keys() - old.keys())
    stale = old.keys() - current.keys()
    updated = sum(position(current[key].metadata) in locations for key in pending)
    batch_size = settings.embedding_batch_size

    for batch in batched(pending, batch_size):
        store.add([current[key] for key in batch], list(batch))

    saved = store.records()
    if not current.keys() <= saved.keys() or store.dimension() != DIMENSION:
        raise RuntimeError("Incomplete writes. Stale records preserved.")
    for batch in batched(sorted(stale), batch_size):
        store.remove(list(batch))
    if store.records().keys() != current.keys() or store.count() != len(current):
        raise RuntimeError("Index verification failed")
    return {
        "Discovered files": result.discovered, "Loaded documents": result.loaded,
        "Generated chunks": len(current), "New": len(pending) - updated,
        "Updated": updated, "Unchanged": len(current) - len(pending),
        "Removed": len(stale) - updated, "Failed documents": result.failed,
        "Stored vectors": store.count(), "Dimension": store.dimension(),
        "Metric": store.metric, "Collection": settings.chroma_collection_name,
        "Database": str(settings.chroma_db_path),
    }
