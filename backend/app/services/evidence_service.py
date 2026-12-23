"""Local checks remove unsafe passages and obvious topic misses before generation."""
import re
from dataclasses import replace
from app.config import Settings
from app.services.citation_service import authorized
from app.services.context_builder import Hit
from app.services.privacy_guard import sensitive
from app.services.query_processor import terms
from app.services.security_guard import suspicious

STOP = set("""the what when how why where which about her his she they does did can was
are and has have for with from tell give explain describe list who this that candidate
profile know current please any there your show provide information used were you""".split())


def concepts(text: str) -> set[str]:
    tokens = {t.rstrip("s") for t in terms(text) if t not in STOP and len(t) > 2}
    if tokens & {"job", "role", "career"}:
        tokens.add("career")
    return tokens


def eligible(question: str, hits: list[Hit], settings: Settings) -> list[Hit]:
    """Lexical minimization is a heuristic. Missing paraphrases can be rejected."""
    selected = []
    wanted = concepts(question)
    if re.fullmatch(r"(?:what|which) (?:is|was) (?:that|the|it)(?: score| year| result)?[?.]?", question, re.I):
        return []
    for hit in hits:
        meta = dict(hit.metadata, chunk_id=hit.chunk_id)
        if not authorized(meta, settings.rag_sources) or not meta.get("evidence", True):
            continue
        text = re.sub(r"(?im)^Sources?:[^\n]+\.pdf[^\n]*$", "", hit.text).strip()
        if not text.strip() or suspicious(text) or sensitive(text):
            continue
        if re.search(r"(?:[A-Za-z]:[\\/]|(?:^|\s)/(?:home|Users|etc|var)/)", text):
            continue
        if wanted & concepts(" ".join((text, meta.get("title", ""), meta.get("section", "")))):
            selected.append(replace(hit, text=text))
    return selected



