"""Keep dense text intact and use a separate technical tokenizer for BM25."""
import re
import unicodedata


def normalize(query: str, limit: int = 512) -> str:
    if not isinstance(query, str) or len(query) > limit:
        raise ValueError("Invalid query type or length")
    text = " ".join(query.split())
    if not text or any(unicodedata.category(c) in {"Cc", "Cs"} for c in text):
        raise ValueError("Empty or malformed query")
    return text


def terms(text: str) -> list[str]:
    tokens = re.findall(r"\w+(?:[.-]\w+)*(?:\+\+|#)?", text.casefold())
    # Match derivations such as educational/education without stemming code names.
    normalized = [t[:-2] if t.isalpha() and t.endswith("tional") else t for t in tokens]
    # Keep the exact variant and also match a version-family query (YOLOv8n -> YOLOv8).
    for token in tokens:
        variant = re.fullmatch(r"([a-z]+v[0-9]+)[a-z]", token)
        if variant:
            normalized.append(variant.group(1))
    return normalized


def validate_filters(filters: dict | None) -> dict:
    """Accept only equality predicates on known scalar fields."""
    if filters is None:
        return {}
    if not isinstance(filters, dict):
        raise ValueError("Expected a filter dictionary")
    for name, value in filters.items():
        if name in ("source", "file_name", "file_type", "title", "section"):
            if isinstance(value, str) and value.strip():
                continue
        elif name in ("chunk_index", "page_number"):
            if type(value) is int and value >= int(name == "page_number"):
                continue
        raise ValueError("Invalid metadata filter")
    return filters


