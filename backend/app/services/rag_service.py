"""Stateless orchestration with shared local and remote clients."""
from contextlib import contextmanager
from time import perf_counter
from typing import Protocol

from langsmith import tracing_context
from app.config import Settings
from app.schemas.rag_response import Draft, RagError, Response, Stats
from app.services.context_builder import build_context, Hit
from app.services.context_formatter import format_context
from app.services.evidence_service import eligible
from app.services.privacy_guard import public_question
from app.services.query_processor import normalize
from app.services.response_validator import abstain, validate_response
from app.services.security_guard import suspicious


class Generator(Protocol):
    def generate(self, payload: dict[str, str], stats: Stats) -> Draft: ...


class Search(Protocol):
    def search(self, query: str) -> list[Hit]: ...


@contextmanager
def stage(stats: Stats, name: str):
    start = perf_counter()
    try:
        yield
    except RagError:
        raise
    except Exception:
        raise RagError(f"{name} failed.") from None
    finally:
        stats.ms[name] = round((perf_counter()-start)*1000, 3)


class RAGService:
    """Inject fakes for offline tests. Only CLI and explicit evaluations call Groq."""
    def __init__(self, settings: Settings, retriever: Search, llm: Generator | None):
        self.settings, self.retriever, self.llm = settings, retriever, llm

    def prepare(self, question: str, stats: Stats) -> Response | tuple[dict, dict, bool]:
        """Run all local gates. Send only authorized material to the generation stage."""
        with stage(stats, "query"):
            query = normalize(question, self.settings.max_query_chars)
            key = self.settings.groq_api_key.get_secret_value()
            if (key and key in query) or suspicious(query):
                return abstain(True)
            query, private = public_question(query)
            if not query:
                return abstain(True)
        with stage(stats, "retrieval"), tracing_context(enabled=False):
            hits = self.retriever.search(query)
        with stage(stats, "context"):
            items = build_context(eligible(query, hits, self.settings), self.settings)
            if not items:
                return abstain(private)
            payload, records = format_context(query, items, self.settings, stats)
            if key and any(key in value for value in payload.values()):
                raise RagError("Sensitive prompt blocked.")
            return payload, records, private

    def ask(self, question: str, stats: Stats | None = None) -> Response:
        stats = stats or Stats()
        with stage(stats, "total"):
            prepared = self.prepare(question, stats)
            if isinstance(prepared, Response):
                return prepared
            payload, records, private = prepared
            if self.llm is None:
                raise RagError("Generation client unavailable.")
            with stage(stats, "generation"):
                draft = self.llm.generate(payload, stats)
            with stage(stats, "validation"):
                response = validate_response(draft, records, self.settings, private)
                key = self.settings.groq_api_key.get_secret_value()
                if key and key in response.model_dump_json():
                    raise RagError("Sensitive output blocked.")
                return response


def create_service(settings: Settings, *, local: bool = False) -> RAGService:
    """Initialize once per CLI process. Suppress tracing for local model operations."""
    from app.services.retriever_service import Retriever
    from app.services.llm_service import LLMService
    try:
        with tracing_context(enabled=False):
            return RAGService(settings, Retriever(settings), None if local else LLMService(settings))
    except RagError:
        raise
    except Exception:
        raise RagError("Initialization failed. Check the collection, cache and configuration.") from None

