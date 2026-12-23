"""Inspect local document metadata. Content preview requires explicit opt-in."""
import argparse
import logging

from pydantic import ValidationError

from app.config import Settings
from app.services.document_processor import process_documents


def main() -> int:
    """Report counts and lengths, returning a nonzero status for failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Show first 200 characters locally")
    args = parser.parse_args()
    try:
        result = process_documents(Settings())
    except ValidationError:
        logging.error("Check settings. Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE.")
        return 2
    except OSError:
        logging.error("Check that KNOWLEDGE_BASE_PATH exists and is readable.")
        return 2

    print("Discovered files:", result.discovered)
    print("Loaded documents (including PDF pages):", result.loaded)
    print("Failed documents (source files):", result.failed)
    print("Skipped files:", result.skipped)
    print("Generated chunks:", len(result.chunks))
    for chunk in result.chunks:
        print(len(chunk.page_content), "characters", chunk.metadata)
    if args.preview and result.chunks:
        print("Sample:", result.chunks[0].page_content[:200])
    return int(result.failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
