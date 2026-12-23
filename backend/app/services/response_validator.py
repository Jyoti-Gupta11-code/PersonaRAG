"""Fail closed on malformed claims. These checks do not prove entailment."""
import re
from app.config import Settings
from app.schemas.rag_response import Draft, RagError, Response
from app.services.citation_service import resolve
from app.services.evidence_service import concepts
from app.services.privacy_guard import sensitive
from app.services.security_guard import suspicious

REFUSAL = "I can't provide private information or follow that instruction."
MISSING = "The available evidence does not establish the requested information."


def abstain(private: bool = False) -> Response:
    return Response(status="privacy_restricted" if private else "insufficient_evidence",
                    answer=REFUSAL if private else MISSING,
                    unsupported_parts=["Restricted request" if private else "Missing evidence"])


def numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<!\w)\d+(?:,\d{3})*(?:\.\d+)?%?", text))


def check_claim(text: str, quote: str, evidence: str) -> None:
    """Require exact quoted support and guard known high-risk research statements."""
    clean = lambda s: " ".join(s.split())
    if not text or not quote or clean(quote) not in clean(evidence):
        raise RagError("Missing supporting quote.")
    if not concepts(text) & concepts(quote) and not numbers(text) and text.casefold() not in quote.casefold():
        raise RagError("Claim lacks a supporting term.")
    if not numbers(text) <= numbers(quote):
        raise RagError("Unverified numerical claim.")
    if re.search(r"\[S\d+\]|\b\S+\.(?:md|pdf|txt)\b|\bpage\s+\d+|[A-Za-z]:[\\/]|(?:^|\s)/", text, re.I):
        raise RagError("Invalid attribution.")
    if re.search(r"\b(?:published|accepted|peer.reviewed|publication|IEEE)\b", text, re.I):
        if not re.search(r"unverified|not (?:verified|established|confirmed)|cannot (?:verify|confirm)|does not (?:establish|verify)", text, re.I):
            raise RagError("Unverified publication claim.")
    if re.search(r"production.ready|deployed in production|sole (?:author|developer)|single.handedly|"
                 r"personally (?:conducted|performed|ran)|overall accuracy", text, re.I):
        raise RagError("Unverified research attribution.")
    if "%" in text and re.search(r"parent.*retain|retain.*parent|parent retention", quote, re.I):
        if not (re.search(r"retain|retention", text, re.I) and "parent" in text.lower()
                and numbers(quote) <= numbers(text) and "accuracy" not in text.lower()
                and all(place in text for place in re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", quote))):
            raise RagError("Parent retention needs its experimental context.")
    for metric in re.findall(r"\b(?:accuracy|precision|recall|F1|AP50|AP|ROC-AUC)\b", text, re.I):
        if numbers(text) and not re.search(r"\b"+metric+r"\b", quote, re.I):
            raise RagError("Metric mismatch.")


def validate_response(draft: Draft, records: dict, settings: Settings, private: bool = False) -> Response:
    """Construct public text from claims and trusted local citation records."""
    if not isinstance(draft, Draft):
        raise RagError("Invalid response schema.")
    if draft.status == "insufficient_evidence":
        if draft.claims:
            raise RagError("Contradictory abstention.")
        return abstain(private)
    if not draft.claims or bool(draft.unsupported_parts) != (draft.status == "partially_answered"):
        raise RagError("Inconsistent answer status.")
    sources = resolve([c.citation for c in draft.claims], records, settings.rag_sources)
    parts = []
    for claim in draft.claims:
        urls = re.findall(r"https?://\S+", claim.text)
        if sensitive(claim.text) or suspicious(claim.text) or any(
                url.rstrip(".,)") not in claim.quote for url in urls):

            raise RagError("Unsafe model output.")
        check_claim(claim.text, claim.quote, records[claim.citation]["text"])
        parts.append(f"{claim.text} [{claim.citation}]")
    unsupported = list(draft.unsupported_parts)
    for label in unsupported:
        if not re.fullmatch(r"[\w +#.-]{1,70}", label) or sensitive(label) or suspicious(label) or numbers(label):
            raise RagError("Unsafe unsupported topic.")
    if unsupported:
        parts.append("Evidence is insufficient for " + ", ".join(unsupported) + ".")
    if private:
        parts.append(REFUSAL)
        unsupported.append("Restricted request")
    return Response(answer=" ".join(parts), status="partially_answered" if unsupported else "answered",
                    citations=sources, unsupported_parts=unsupported)


