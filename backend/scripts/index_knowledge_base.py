"""Synchronize the private local index without displaying chunk text."""
from time import perf_counter

from app.config import Settings
from app.services.indexing_service import index_knowledge_base


def main() -> None:
    """Print verified counts and wall time."""
    start = perf_counter()
    for label, value in index_knowledge_base(Settings()).items():
        print(f"{label}: {value}")
    print(f"Index time: {perf_counter()-start:.3f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Index failed ({type(exc).__name__}). Check sources, cache and configuration.") from None
