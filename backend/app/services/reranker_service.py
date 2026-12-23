"""Optional local pair scoring. No network fallback."""
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, name: str):
        self.model = CrossEncoder(name, device="cpu", local_files_only=True)

    def rank(self, query: str, candidates: dict[str, str]) -> list[tuple[str, float]]:
        if not candidates:
            return []
        pairs = [(query, text) for text in candidates.values()]
        scores = self.model.predict(pairs, show_progress_bar=False)
        return sorted(zip(candidates, map(float, scores), strict=True), key=lambda p: -p[1])
