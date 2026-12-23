"""Structured evidence only. Estimate English text at roughly three UTF-8 bytes per token."""
from dataclasses import dataclass
from app.config import Settings
from app.services.query_processor import terms


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    metadata: dict
    rank: int
    strategy: str
    score_type: str
    score: float | None
    distance: float | None = None

    @property
    def source(self) -> str:
        return self.metadata["source"]


def estimate_tokens(text: str) -> int:
    """Allow for punctuation and identifiers in English. This is a soft estimate."""
    return (len(text.encode("utf-8")) + 2) // 3


def build_context(hits: list[Hit], settings: Settings) -> list[dict]:
    """Keep rank order. Attach alternate citations to identical evidence."""
    selected = []
    seen = set()
    remaining = settings.max_context_tokens
    for hit in hits:
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        citation = dict(hit.metadata, chunk_id=hit.chunk_id)
        cost = estimate_tokens(str(citation)) + 8
        words = terms(hit.text)
        shingles = set(zip(words, words[1:], words[2:]))
        for item in selected:
            previous = item["shingles"]
            if item["text"] == hit.text:
                if cost <= remaining:
                    item["sources"].append(citation)
                    remaining -= cost
                break
            if min(len(previous), len(shingles)) >= 5 and (
                len(previous & shingles) / min(len(previous), len(shingles)) >= 0.85
            ):
                break
        else:
            cost += estimate_tokens(hit.text) + 8
            if cost <= remaining and len(selected) < settings.max_context_chunks:
                selected.append(dict(text=hit.text, sources=[citation], shingles=shingles))
                remaining -= cost
    return [dict(text=item["text"], sources=item["sources"]) for item in selected]

