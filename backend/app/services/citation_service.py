"""Resolve source labels using only application-owned metadata."""
import re
from app.schemas.rag_response import Source, RagError
from app.services.privacy_guard import sensitive
from app.services.security_guard import suspicious


def authorized(meta: dict, allowed: tuple[str, ...]) -> bool:
    name = meta.get("source")
    if name not in allowed or not re.fullmatch(r"[\w.-]+\.(?:md|txt|markdown|pdf)", name):
        return False
    if meta.get("file_name", name) != name or not re.fullmatch(r"[a-f0-9]{64}", meta.get("chunk_id","")):
        return False
    page = meta.get("page_number")
    if page is not None and (type(page) is not int or page < 1):
        return False
    fields = " ".join([name, meta.get("title",""), meta.get("section","")])
    return not (sensitive(fields) or suspicious(fields) or re.search(r"[A-Za-z]:[\\/]|(?:^|\s)/",fields))


def resolve(labels: list[str], records: dict, allowed: tuple[str, ...]) -> list[Source]:
    """The model never determines filenames or pages."""
    sources = []
    seen = set()
    for label in dict.fromkeys(labels):
        if not re.fullmatch(r"S[1-9]\d*", label) or label not in records:
            raise RagError("Unknown evidence reference.")
        for meta in records[label]["sources"]:
            if not authorized(meta, allowed):
                raise RagError("Unauthorized evidence.")
            if meta["chunk_id"] in seen:
                continue
            seen.add(meta["chunk_id"])
            sources.append(Source(citation_id=label, file_name=meta["source"],
                                  chunk_id=meta["chunk_id"], title=meta.get("title",""),
                                  section=meta.get("section",""), page_number=meta.get("page_number")))
    if labels and not sources:
        raise RagError("Missing provenance.")
    return sources
