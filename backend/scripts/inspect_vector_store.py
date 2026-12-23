"""Diagnostic queries only. No generation or external requests."""
import argparse

from app.config import Settings
from app.services.vector_store import VectorStore

QUESTIONS = [
    "What programming languages does the candidate know?",
    "Explain Sample Project duplicate detection.",
    "What is the candidate's educational background?",
    "What technologies were used in the sample application?",
    "What are the limitations of Sample Project research?",
]


def main() -> None:
    """Reopen an existing collection and display raw distances."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    store = VectorStore(Settings(), create=False)
    print(store.count(), "vectors, dimension", store.dimension(), "metric", store.metric)
    print("Raw cosine distance (lower is closer), not a relevance percentage.")
    for query in QUESTIONS:
        print(query)
        for rank, (doc, distance) in enumerate(store.search(query), 1):
            print(rank, doc.metadata["source"], doc.metadata["chunk_index"], f"{distance:.6f}")
            if args.preview:
                print(doc.page_content[:120])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Inspection failed ({type(exc).__name__}). Check model and index.") from None
