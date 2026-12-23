"""Run local ingestion without persistence or network calls."""
import logging
from dataclasses import dataclass, field

from langchain_core.documents import Document

from app.config import Settings
from app.services.document_loader import SUPPORTED, discover_files, load_documents
from app.services.text_splitter import split_documents
from app.utils.text_cleaner import clean_text

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Separate file counts from usable documents, which may be PDF pages."""
    discovered: int = 0
    loaded: int = 0
    failed: int = 0
    skipped: int = 0
    chunks: list[Document] = field(default_factory=list)


def process_documents(settings: Settings) -> ProcessingResult:
    """Process independent files and continue after individual read failures."""
    root = settings.knowledge_base_path
    files = discover_files(root)
    result = ProcessingResult(discovered=len(files))
    for path in files:
        source = path.relative_to(root)
        if path.suffix.lower() not in SUPPORTED:
            logger.warning("Unsupported format: %s", source)
            result.skipped += 1
            continue
        try:
            documents = load_documents(path, root)
        except Exception as error:
            # Third-party parsers raise different exceptions. Never log raw input.
            reason = "invalid UTF-8" if isinstance(error.__cause__, UnicodeError) else type(error).__name__
            logger.error("Cannot load %s (%s)", source, reason)
            result.failed += 1
            continue

        usable = []
        for doc in documents:
            if not doc.page_content.strip():
                continue
            doc.page_content = clean_text(doc.page_content)
            if doc.page_content.strip():
                usable.append(doc)
        if not usable or len(usable) < len(documents):
            hint = " PDF may require OCR." if path.suffix.lower() == ".pdf" else ""
            logger.warning("Empty file or page in %s.%s", source, hint)
        if not usable:
            result.skipped += 1
            continue
        result.loaded += len(usable)
        result.chunks.extend(split_documents(usable, settings))
    return result
