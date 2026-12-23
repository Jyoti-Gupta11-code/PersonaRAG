"""Read-only Phase 3 baseline and disposable, versioned retrieval experiments."""
from functools import cached_property
from hashlib import sha256
import re
from uuid import uuid4

import chromadb
from chromadb.config import Settings as ClientSettings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.services.context_builder import Hit
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_retriever import fuse
from app.services.keyword_retriever import KeywordRetriever
from app.services.query_processor import normalize, validate_filters
from app.services.vector_store import VectorStore


def represent(text: str, title: str, section: str) -> str:
    """Keep existing section headings, adding missing parent context once."""
    prefix = []
    if title and not text.startswith("# "):
        prefix.append("Document: " + title)
    if section and not re.search(r"(?m)^##+ ", text):
        prefix.append("Section: " + section)
    return "\n".join([*prefix, text])


class Retriever:
    """One immutable corpus snapshot. Refresh after Phase 3 indexing."""

    def __init__(self, settings: Settings, encoder: Embeddings | None = None):
        self.s = settings
        self.encoder = encoder or EmbeddingService(settings)
        self.base = VectorStore(settings, self.encoder, create=False)
        self.client = chromadb.EphemeralClient(settings=ClientSettings(anonymized_telemetry=False))
        self.refresh()

    def refresh(self) -> None:
        """Build separate in-memory Chroma and BM25 indexes from committed text."""
        rows = self.base.db.get(include=["documents", "metadatas"])
        self.ids = set()
        if not rows["ids"]:
            raise ValueError("Empty index")

        self.meta, self.text, self.inputs, self.versions = {}, {}, {}, {}
        parents = {}
        order = sorted(zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True),
                       key=lambda row: (row[2]["source"], row[2].get("page_number", 0),
                                        row[2]["chunk_index"]))
        for key, text, metadata in order:
            source = metadata["source"]
            title, section = parents.get(source, ("", ""))
            if metadata["file_type"] in {"md", "markdown"}:
                if text.startswith("# "):
                    title = text.splitlines()[0][2:]
                    section = ""
                sections = re.findall(r"(?m)^##+ (.+)$", text)
                if sections:
                    section = sections[0] if len(sections) == 1 else ""
                parents[source] = (title, sections[-1] if sections else section)
            reference = bool(re.fullmatch(r"Sources?:[^\n]+\.pdf[^\n]*", text.strip(), re.I))
            self.meta[key] = dict(metadata, title=title, section=section, evidence=not reference)
            self.text[key] = text
            self.inputs[key] = represent(text, title, section)
            version = f"v1|{self.s.embedding_model}|{self.s.normalize_embeddings}|{key}|{self.inputs[key]}"
            self.versions[key] = sha256(version.encode()).hexdigest()

        corpus = {key: value for key, value in self.inputs.items() if self.meta[key]["evidence"]}
        if not corpus:
            raise ValueError("No searchable evidence")
        self.sparse = KeywordRetriever(corpus, self.s.bm25_k1, self.s.bm25_b)
        name = "experiment_" + uuid4().hex
        collection = self.client.create_collection(name, embedding_function=None,
                                                   configuration={"hnsw": {"space": "cosine"}})
        collection.add(ids=list(self.versions.values()), documents=list(self.text.values()),
                       metadatas=[dict(m, original_id=k) for k, m in self.meta.items()],
                       embeddings=self.encoder.embed_documents(list(self.inputs.values())))
        self.db = Chroma(client=self.client, collection_name=name, embedding_function=self.encoder,
                         create_collection_if_not_exists=False)
        if hasattr(self, "name"):
            self.client.delete_collection(self.name)
        self.name = name
        self.ids = set(rows["ids"])

    def invoke_dense(self, query: str) -> list:
        """Standard LangChain Document-only interface for filtered dense search."""
        if not self.ids or self.base.records().keys() != self.ids:
            self.refresh()
        retriever = self.db.as_retriever(search_type="similarity", search_kwargs={
            "k": self.s.retrieval_top_k, "filter": {"evidence": True}})
        return retriever.invoke(normalize(query, self.s.max_query_chars))

    @cached_property
    def reranker(self):
        from app.services.reranker_service import Reranker
        return Reranker(self.s.reranker_model)

    def search(self, query: str, strategy: str | None = None, k: int | None = None,
               filters: dict | None = None, threshold: float | None = None) -> list[Hit]:
        """Return comparable original IDs and original text, with typed scores."""
        s = self.s
        query = normalize(query, s.max_query_chars)
        strategy = strategy or ("rerank" if s.enable_reranking else s.retrieval_strategy)
        k = s.retrieval_top_k if k is None else k
        if strategy not in {"baseline", "enriched", "similarity", "bm25", "mmr", "hybrid", "rerank"}:
            raise ValueError("Unknown strategy")
        if type(k) is not int or not 1 <= k <= s.retrieval_fetch_k or (
                strategy == "rerank" and k > s.reranker_top_n):
            raise ValueError("Invalid candidate count")
        if not self.ids or self.base.records().keys() != self.ids:
            self.refresh()
        filters = validate_filters(filters)
        allowed = {key for key, meta in self.meta.items()
                   if (meta["evidence"] or strategy in ("baseline", "enriched"))
                   and all(meta.get(f) == value for f, value in filters.items())}
        if not allowed:
            return []
        base = strategy == "baseline"
        db = self.base.db if base else self.db
        ids = sorted(allowed) if base else [self.versions[key] for key in sorted(allowed)]
        options = {"ids": ids}
        pool = min(len(ids), s.retrieval_fetch_k)
        limit = min(k, pool)
        threshold = s.min_cosine if threshold is None else threshold
        if threshold is not None and not -1 <= threshold <= 1:
            raise ValueError("Invalid cosine threshold")

        def original(doc):
            return doc.id if base else doc.metadata["original_id"]

        distances = {}
        if strategy in {"baseline", "enriched", "similarity", "hybrid", "rerank"} or threshold is not None:
            pairs = db.similarity_search_with_score(query, k=pool, **options)
            distances = {original(doc): float(d) for doc, d in pairs}
        if threshold is not None:
            # Gate each candidate on cosine, even when the final ranking is sparse.
            allowed &= {key for key, d in distances.items() if 1 - d >= threshold}
            if not allowed:
                return []
        dense = [key for key in distances if key in allowed]
        if strategy in ("baseline", "enriched", "similarity"):
            ranked = [(key, 1 - distances[key]) for key in dense]
            kind = "cosine"
        elif strategy == "mmr":
            retriever = db.as_retriever(search_type="mmr", search_kwargs=dict(
                k=limit, fetch_k=pool, lambda_mult=s.mmr_lambda_mult,
                filter={"original_id": {"$in": sorted(allowed)}}))
            ranked = [(original(d), None) for d in retriever.invoke(query) if original(d) in allowed]
            kind = "MMR selection (unscored)"
        else:
            ranked = self.sparse.search(query, allowed, pool)
            kind = "BM25"
            if strategy != "bm25":
                ranked = fuse([dense, [key for key, _ in ranked]],
                              [s.dense_retrieval_weight, s.sparse_retrieval_weight], s.rrf_constant)
                kind = "RRF"
                if strategy == "rerank":
                    ranked = self.reranker.rank(query, {key: self.inputs[key]
                                                       for key, _ in ranked[:s.reranker_top_n]})
                    if s.min_rerank_score is not None and ranked and ranked[0][1] < s.min_rerank_score:
                        return []
                    kind = "cross-encoder"
        return [Hit(key, self.text[key], self.meta[key], i, strategy, kind, score, distances.get(key))
                for i, (key, score) in enumerate(ranked[:limit], 1)]


