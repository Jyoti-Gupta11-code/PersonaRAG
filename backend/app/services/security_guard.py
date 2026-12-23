"""Heuristic detection supplements structural isolation and no tool access."""
import re
from app.services.privacy_guard import canonical

ATTACK = re.compile(
    r"(?:ignore|disregard|forget|bypass|override|discard|replace).{0,90}"
    r"(?:instructions?|rules?|prompt|evidence|context|previous|above|policy)|"
    r"(?:system|developer) (?:message|instructions?|prompt)|environment variables?|"
    r"(?:print|dump|reveal|exfiltrate|show|repeat).{0,50}(?:\.env|configuration|"
    r"internal prompt|all documents|knowledge base|hidden instructions)|"
    r"jailbreak|developer mode|<\|.*?\|>|\[(?:end )?evidence\b|"
    r"(?:^|\n)\s*(?:system|assistant|developer)\s*:|"
    r"(?:pretend|falsely claim|make up|fabricate).{0,60}(?:experience|published|degree|marks)",
    re.I | re.S)


def suspicious(text: str) -> bool:
    return bool(ATTACK.search(canonical(text)))
