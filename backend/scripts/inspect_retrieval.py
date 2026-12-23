"""Inspect local evidence without logging queries or generating answers."""
import argparse
from time import perf_counter

from app.config import Settings
from app.services.context_builder import build_context
from app.services.retriever_service import Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="What programming languages does the candidate know?")
    parser.add_argument("--strategy", choices=["baseline", "enriched", "similarity", "mmr",
                                               "bm25", "hybrid", "rerank"])
    parser.add_argument("--k", type=int)
    parser.add_argument("--source")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--rerank-floor", type=float)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    settings = Settings(**({"min_rerank_score": args.rerank_floor} if args.rerank_floor is not None else {}))
    engine = Retriever(settings)
    method = args.strategy or ("rerank" if settings.enable_reranking else settings.retrieval_strategy)
    if method == "rerank":
        engine.reranker
    start = perf_counter()
    hits = engine.search(args.query, method, args.k, {"source": args.source} if args.source else {},
                         threshold=args.threshold)
    print("Query:", repr(args.query), "Strategy:", method, f"{1000*(perf_counter()-start):.2f} ms")
    for hit in hits:
        print(hit.rank, hit.chunk_id, hit.source, hit.metadata["chunk_index"],
              hit.score_type, hit.score, "distance", hit.distance)
        if args.preview:
            print(hit.text[:120])
    print("Selected context chunks:", len(build_context(hits, settings)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Inspection failed ({type(exc).__name__}). Check options, cache and index.") from None
