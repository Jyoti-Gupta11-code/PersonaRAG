"""Light normalization for extracted text."""
import re


def clean_text(text: str) -> str:
    """Keep indentation, headings and paragraph boundaries while removing noise."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    lines = [line.rstrip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")
