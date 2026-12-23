"""Run the private, local benchmark with optional CPU cross-encoder."""
import argparse
from time import perf_counter
from app.config import Settings
from app.services.retriever_service import Retriever
from evaluation.evaluate_retrieval import benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Specify positive repetitions")
    start = perf_counter()
    engine = Retriever(Settings(min_cosine=None, min_rerank_score=None))
    print("Snapshot and encoder startup seconds", perf_counter()-start, flush=True)
    benchmark(engine, args.repeats, args.rerank)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Benchmark failed ({type(exc).__name__}). Check index, labels and model cache.") from None

