"""Adapt local LangChain loaders to a small, portable metadata schema."""
import logging
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


def discover_files(root: Path) -> list[Path]:
    """List visible files in stable order, including unsupported files for reporting."""
    if not root.is_dir():
        raise FileNotFoundError("Knowledge base directory missing")
    # Unlike rglob, iterdir propagates unreadable-directory errors. A partial
    # scan could otherwise make the indexer treat inaccessible files as deleted.
    files = []
    for path in root.iterdir():
        if path.name.startswith(".") or path.is_symlink() or path.is_junction():
            continue
        if path.is_dir():
            files.extend(discover_files(path))
        elif path.is_file():
            files.append(path)
        else:
            raise OSError("Could not classify a knowledge base entry")
    return sorted(files)


def load_documents(path: Path, root: Path) -> list[Document]:
    """Read one supported file, retaining only safe relative source metadata."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError("Unsupported format")
    if suffix == ".pdf":
        try:
            import pymupdf  # Check native library availability before parsing.
        except (ImportError, OSError):
            logging.getLogger(__name__).warning("PyMuPDF unavailable. Using PyPDFLoader.")
            loader = PyPDFLoader(str(path), mode="page")
        else:
            loader = PyMuPDFLoader(str(path), mode="page")
    else:
        loader = TextLoader(str(path), encoding="utf-8-sig")

    documents = loader.load()
    for number, doc in enumerate(documents, start=1):
        doc.metadata = {
            "file_name": path.name,
            "source": path.relative_to(root).as_posix(),
            "file_type": suffix[1:],
        }
        if suffix == ".pdf":
            doc.metadata["page_number"] = number
    return documents


