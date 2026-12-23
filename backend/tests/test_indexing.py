"""Real temporary Chroma storage with offline, deterministic unit vectors."""
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.services.indexing_service import chunk_id, index_knowledge_base
from app.services.vector_store import VectorStore


class FakeEncoder(Embeddings):
    """Two orthogonal directions make the expected nearest neighbor explicit."""
    calls = 0

    def embed_query(self, text: str) -> list[float]:
        return ([1., 0.] if "cat" in text else [0., 1.]) + [0.] * 382

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    root = tmp_path / "sources"
    root.mkdir()
    (root / "pets.md").write_text("cat")
    (root / "other.txt").write_text("dog")
    return Settings(_env_file=None, knowledge_base_path=root, chroma_db_path=tmp_path / "index",
                    embedding_batch_size=1, chunk_size=50, chunk_overlap=5)


def test_ids_and_page_metadata(settings):
    doc = Document(page_content="cat", metadata=dict(source="a.pdf", page_number=1,
                   chunk_index=0, file_type="pdf", file_name="a.pdf"))
    key = chunk_id(doc)
    assert chunk_id(doc.model_copy()) == key
    store = VectorStore(settings, FakeEncoder())
    store.add([doc], [key])
    assert store.records()[key] == doc.metadata
    for field, value in dict(source="b.pdf", page_number=2, chunk_index=1).items():
        changed = doc.model_copy(deep=True)
        changed.metadata[field] = value
        assert chunk_id(changed) != key


def test_incremental_and_search(settings):
    encoder = FakeEncoder()
    root = settings.knowledge_base_path
    assert index_knowledge_base(settings, encoder)["New"] == 2
    assert encoder.calls == 2
    assert index_knowledge_base(settings, encoder)["Unchanged"] == 2
    assert encoder.calls == 2
    reopened = VectorStore(settings, encoder, create=False)
    doc, score = reopened.search("cat", 1)[0]
    assert doc.metadata["source"] == "pets.md" and score == pytest.approx(0)
    assert reopened.metric == "cosine"
    (root / "other.txt").write_text("cat")
    result = index_knowledge_base(settings, encoder)
    assert result["Updated"] == 1 and encoder.calls == 3
    assert {d.metadata["source"] for d, _ in reopened.search("cat", 2)} == {"pets.md", "other.txt"}
    (root / "pets.md").unlink()
    assert index_knowledge_base(settings, encoder)["Removed"] == 1
    assert reopened.count() == 1
    (root / "other.txt").write_text("a" * 110)
    assert index_knowledge_base(settings, encoder)["Stored vectors"] == 3
    settings.chunk_size = 120
    assert index_knowledge_base(settings, encoder)["Removed"] == 2
    assert reopened.count() == 1


@pytest.mark.parametrize("change", [{"embedding_model": "different"}, {"normalize_embeddings": False}])
def test_incompatible(settings, change):
    index_knowledge_base(settings, FakeEncoder())
    with pytest.raises(ValueError, match="Incompatible"):
        index_knowledge_base(settings.model_copy(update=change), FakeEncoder())


def test_failure_protection(settings, monkeypatch):
    encoder = FakeEncoder()
    root = settings.knowledge_base_path
    index_knowledge_base(settings, encoder)
    store = VectorStore(settings, encoder)
    before = store.records()
    (root / "pets.md").unlink()
    other = root / "other.txt"
    other.write_text("new")
    with monkeypatch.context() as patch:
        def fail(texts):
            raise RuntimeError("simulated encoder failure")
        patch.setattr(encoder, "embed_documents", fail)
        with pytest.raises(RuntimeError):
            index_knowledge_base(settings, encoder)
    assert store.records() == before
    for data in (b"\xff", b""):
        other.write_bytes(data)
        with pytest.raises(ValueError):
            index_knowledge_base(settings, encoder)
        assert store.records() == before
    other.unlink()
    with pytest.raises(ValueError):
        index_knowledge_base(settings, encoder)
    root.rmdir()
    with pytest.raises(FileNotFoundError):
        index_knowledge_base(settings, encoder)
    assert store.records() == before
