"""Offline Phase 4 tests. No access to personal documents or model weights."""
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pydantic import ValidationError

from app.config import Settings
from app.services.context_builder import Hit, build_context
from app.services.hybrid_retriever import fuse
from app.services.indexing_service import index_knowledge_base
from app.services.keyword_retriever import KeywordRetriever
from app.services.query_processor import normalize, terms, validate_filters
from app.services.retriever_service import Retriever
from evaluation.metrics import aggregate, metrics, latency
from evaluation.evaluate_retrieval import calibrate


@pytest.mark.parametrize("bad", [None, 4, [], "", " \t", "\x00", "a"*513])
def test_reject(bad):
    with pytest.raises(ValueError):
        normalize(bad)


def test_terms():
    text = "C++ C# Node.js ResNet50 YOLOv8 JWT SHA-256"
    assert normalize("  "+text+"\n") == text
    assert terms(text) == text.lower().split()
    assert terms("YOLOv8n") == ["yolov8n", "yolov8"]
    assert terms("education") == terms("educational")


@pytest.mark.parametrize("bad", [{"retrieval_strategy":"other"}, {"retrieval_top_k":0},
    {"retrieval_fetch_k":4}, {"mmr_lambda_mult":1.1}, {"max_context_tokens":0},
    {"dense_retrieval_weight":0, "sparse_retrieval_weight":0}, {"reranker_top_n":0}])
def test_config(bad):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **bad)


def test_filters():
    for bad in [{"source":{"$ne":1}}, {"chunk_index":True}, {"page_number":0}, {"bad":"x"}]:
        with pytest.raises(ValueError):
            validate_filters(bad)


def test_bm25_and_fusion():
    sparse = KeywordRetriever({"x":"C++ Node.js", "y":"C#"}, 1.5, .75)
    assert sparse.search("C#", {"x","y"}, 1)[0][0] == "y"
    assert not sparse.search("C#", {"x"}, 2)
    assert not sparse.search("Zzzz", {"x","y"}, 2)
    result = fuse([["a","a","b"],["b"]],[.5,.5],60)
    assert len(result)==2 and result[0][0]=="b"
    assert result[0][1] == pytest.approx(.5/62+.5/61)


class Fake(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        index = 0 if "cat" in text else 1 if "dog" in text else 2
        return [float(i==index) for i in range(384)]


@pytest.fixture
def local(tmp_path):
    root = tmp_path/"docs"
    root.mkdir()
    (root/"a.md").write_text("# Pets\n\ncat")
    (root/"b.md").write_text("dog")
    (root/"c.md").write_text("Sources: demo.pdf")
    settings = Settings(_env_file=None, knowledge_base_path=root, chroma_db_path=tmp_path/"db",
                        retrieval_top_k=1, min_rerank_score=None, min_cosine=None)
    index_knowledge_base(settings, Fake())
    return Retriever(settings, Fake())


def test_dense_and_filters(local):
    assert local.invoke_dense("cat")[0].metadata["source"]=="a.md"
    assert local.search("cat","baseline",1)[0].distance == pytest.approx(0)
    for mode in ("similarity","hybrid","bm25","mmr"):
        assert len(local.search("dog",mode,1))==1
        assert local.search("dog",mode,filters={"source":"b.md"})[0].source=="b.md"
        assert not local.search("cat",mode,filters={"source":"c.md"})
    assert not local.search("weather","similarity",threshold=.5)
    assert local.search("cat","mmr",filters={"source":"b.md"})[0].source=="b.md"
    assert local.search("cat","similarity",filters={"source":"b.md"})[0].source=="b.md"
    assert local.search("cat","similarity",threshold=.5)[0].score == pytest.approx(1)


def test_synchronization(local):
    root = local.s.knowledge_base_path
    (root/"a.md").unlink()
    (root/"b.md").write_text("bird")
    index_knowledge_base(local.s, Fake())
    assert not local.search("cat dog","bm25")
    assert local.search("bird","bm25")[0].source=="b.md"


def test_reranking(local):
    from app.services.reranker_service import Reranker
    fake = Reranker.__new__(Reranker)
    fake.model = Mock()
    fake.model.predict.return_value = [-2, 3]
    assert fake.rank("q",{"a":"first","b":"second"}) == [("b",3),("a",-2)]
    assert not fake.rank("q",{})
    local.__dict__["reranker"] = fake
    local.s.min_rerank_score = 4
    assert not local.search("cat","rerank")


def test_context():
    def hit(key, text):
        return Hit(key,text,{"source":key},1,"test","test",0.)
    text = "one two three four five six seven eight nine ten"
    hits = [hit("a",text),hit("a",text),hit("b",text),hit("c",text+" eleven"),hit("d","new")]
    s = Settings(_env_file=None, max_context_chunks=1)
    assert not build_context([],s)
    items = build_context(hits,s)
    assert len(items)==1 and len(items[0]["sources"])==2
    s.max_context_tokens=2
    assert not build_context(hits,s)


def test_metrics():
    m = metrics(["x","a","b"],{"a","b"},3)
    assert m["precision"]==2/3 and m["recall"]==1 and m["mrr"]==.5
    assert m["map"]==(.5+2/3)/2
    assert m["ndcg"]==pytest.approx(.6934264)
    assert metrics([],{"a"},3)["hit"]==0
    assert aggregate([m,metrics([],set(),3)])["reject"]==1
    assert latency(list(range(1,21)))["p95_ms"]==19
    rows=[dict(split="tune",id="a",answerable=True),dict(split="tune",id="b",answerable=False)]
    assert .1 < calibrate(rows,{"a":.8,"b":.1}) <= .8

