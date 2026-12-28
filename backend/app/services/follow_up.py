"""Resolve explicit follow-up references from prior user questions."""

import re

from app.services.privacy_guard import sensitive
from app.services.query_processor import normalize
from app.services.security_guard import suspicious

REFERENCE = re.compile(r"\b(?:that|this|the) (?:project|tool|system)\b|\b(?:it|its)\b", re.I)
TOPIC = re.compile(
    r"^(?:what (?:is|was) |(?:tell me )?about |describe |explain )"
    r"(?:the )?([\w][\w .+#-]{1,79}?)\??$", re.I,
)
AMBIGUOUS = re.compile(r"\b(?:and|or|versus|vs|it|its|this|that|candidate|projects|tools|systems)\b", re.I)


def resolve(question: str, history: list[str], limit: int, secret: str) -> str | None:
    """Return a standalone retrieval query, or None when clarification is needed."""
    if not REFERENCE.search(question) or sensitive(question) or suspicious(question):
        return question
    if secret and secret in question:
        return question
    topics = {}
    for prior in reversed(history):
        try:
            prior = normalize(prior, limit)
        except ValueError:
            return None
        if sensitive(prior) or suspicious(prior) or (secret and secret in prior):
            return None
        if REFERENCE.search(prior) and not TOPIC.fullmatch(prior):
            continue
        match = TOPIC.fullmatch(prior)
        if not match or AMBIGUOUS.search(match[1]):
            return None
        topic = re.sub(r"\s+(?:project|tool|system)$", "", match[1], flags=re.I).strip(" .")
        if not topic:
            return None
        topics.setdefault(topic.casefold(), topic)
    if len(topics) != 1:
        return None
    topic = next(iter(topics.values()))
    resolved = REFERENCE.sub(
        lambda match: f"{topic}'s" if match[0].lower() == "its" else topic, question,
    )
    return resolved if len(resolved) <= limit else None
