"""Separate provider output from the response safe for callers."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Claim(Strict):
    text: str
    citation: str
    quote: str


class Draft(Strict):
    """Provider supplies a single supporting excerpt per atomic assertion."""
    status: Literal["answered", "partially_answered", "insufficient_evidence"]
    claims: list[Claim]
    unsupported_parts: list[str]


class Source(Strict):
    citation_id: str
    file_name: str
    chunk_id: str
    title: str = ""
    section: str = ""
    page_number: int | None = None


class Response(Strict):
    answer: str = Field(min_length=1)
    status: Literal["answered", "partially_answered", "insufficient_evidence", "privacy_restricted"]
    citations: list[Source] = Field(default_factory=list)
    unsupported_parts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RagError(Exception):
    """Operational failure with a fixed, public message."""


class Stats(BaseModel):
    calls: int = 0
    retries: int = 0
    usage: dict[str, int] | None = None
    ms: dict[str, float] = Field(default_factory=dict)
    estimated_input: int = 0
    evidence_count: int = 0
