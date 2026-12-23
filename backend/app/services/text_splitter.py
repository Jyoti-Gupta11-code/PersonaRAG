"""Split each source separately so citations stay accurate."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """Return indexed chunks, numbering from zero within each document or page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks = []
    for doc in documents:
        for index, chunk in enumerate(splitter.split_documents([doc])):
            chunk.metadata["chunk_index"] = index
            chunks.append(chunk)
    return chunks
