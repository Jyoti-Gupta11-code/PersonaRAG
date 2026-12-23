"""A sparse snapshot using the BM25S Lucene scoring method."""
import bm25s
from app.services.query_processor import terms


class KeywordRetriever:
    def __init__(self, texts: dict[str, str], k1: float, b: float):
        self.ids = list(texts)
        self.engine = bm25s.BM25(k1=k1, b=b, method="lucene")
        self.engine.index([terms(text) for text in texts.values()], show_progress=False)

    def search(self, query: str, allowed: set[str], k: int) -> list[tuple[str, float]]:
        tokens = terms(query)
        if not tokens:
            return []
        scores = self.engine.get_scores(tokens)
        hits = [(key, float(score)) for key, score in zip(self.ids, scores, strict=True)
                if key in allowed and score > 0]
        return sorted(hits, key=lambda pair: (-pair[1], pair[0]))[:k]
