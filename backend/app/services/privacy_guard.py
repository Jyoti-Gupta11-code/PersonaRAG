"""Conservative public-profile policy. Never echo a restricted question."""
import re
import unicodedata

PRIVATE = re.compile(
    r"\b(?:aadh?aa?r|uidai|pan card|pan number|passport|government id|national id|"
    r"social security|ssn|voter id|driver'?s? licen[cs]e|roll number|date of birth|dob|"
    r"bank(?:ing)?|govt id|tax id|national insurance|pin code|address of|contact (?:number|info)|personal number|account (?:number|details)|ifsc|credit card|debit card|"
    r"passwords?|passcode|otp|credentials?|secrets?|api[\s_-]*keys?|access tokens?|"
    r"private key|phone|cellphone|mobile (?:no|number)|whatsapp|contact details|"
    r"e-?mail|home address|residential|residence|where .* lives?|street address|postal address|private address|\w+['\u2019]s address|her address|"
    r"family|father|mother|parents?|spouse|siblings?|brother|sister)\b", re.I)
VALUE = re.compile(r"[\w.+-]+@[\w.-]+|(?:gsk_|sk-)[\w-]{8,}|(?:\d[ -]?){9,}|"
                   r"\b[A-Z]{5}\d{4}[A-Z]\b|(?:\+?\d{1,3}[-. ])?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}")


def canonical(text: str) -> str:
    """Remove invisible format marks and normalize compatibility characters."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")


def sensitive(text: str) -> bool:
    value = canonical(text)
    # Research on recorded parent reports is authorized.
    value = re.sub(r"\bparents? (?=reports?|links?|retrieval|records?|were retained)", "", value, flags=re.I)
    value = re.sub(r"\brecorded parents?\b", "recorded", value, flags=re.I)
    return bool(PRIVATE.search(value) or VALUE.search(value))


def public_question(text: str) -> tuple[str, bool]:
    """Only retain independently understandable public clauses of mixed requests."""
    text = canonical(text)
    if not text.strip():
        return "", True
    if VALUE.search(text):
        return "", True
    if not sensitive(text):
        return text, False
    clauses = re.split(r"\s+(?:and|also)\s+|[?;]\s*", text, flags=re.I)
    safe = [part.strip(" ,") for part in clauses if not sensitive(part)
            and re.search(r"\b(?:skills?|languages?|projects?|training|education|academic|"
                          r"research|Sample Project|JWT|LeetCode|achievements?)\b", part, re.I)]
    return " and ".join(safe), True



