"""Synthetic smoke test. No knowledge base access."""
import argparse
from math import hypot, sumprod
from time import perf_counter

from app.config import Settings
from app.services.embedding_service import EmbeddingService


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two validated nonzero vectors."""
    return sumprod(a, b) / (hypot(*a) * hypot(*b))


def main() -> None:
    """Time model startup separately from inference."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Allow model download")
    args = parser.parse_args()
    settings = Settings()
    print("Model:", settings.embedding_model, "Device:", settings.embedding_device)
    start = perf_counter()
    service = EmbeddingService(settings, download=args.download)
    service.model
    ready = perf_counter()
    a = service.embed_query("I am a Python developer.")
    b, c = service.embed_documents(["I develop applications using Python.", "The weather is sunny today."])
    print("Dimension:", len(a), "First five:", [round(x, 7) for x in a[:5]])
    print(f"Cosine similarity: related {cosine(a,b):.6f}, unrelated {cosine(a,c):.6f}")
    print(f"Load {ready-start:.3f}s, encode {perf_counter()-ready:.3f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"{type(exc).__name__}: check configuration, device and cache (--download).") from None
