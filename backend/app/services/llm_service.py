"""One reusable LCEL chain with a single bounded retry owner."""
import logging
import time

import groq
from langchain_groq import ChatGroq
from langsmith import tracing_context

from app.config import Settings
from app.prompts.rag_prompt import PROMPT
from app.schemas.rag_response import Draft, RagError, Stats

logger = logging.getLogger(__name__)


class LLMService:
    def __init__(self, settings: Settings):
        if not settings.groq_api_key.get_secret_value().strip():
            raise RagError("Groq key missing.")
        self.retries = settings.llm_max_retries

        model = ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key,
                         base_url="https://api.groq.com", temperature=settings.llm_temperature,
                         timeout=settings.llm_timeout_seconds, max_retries=0, cache=False,
                         max_tokens=settings.llm_max_output_tokens, reasoning_effort="low")
        method = settings.llm_output_method
        output = model.with_structured_output(Draft, method=method, include_raw=True,
                                              strict=True if method == "json_schema" else None)
        self.chain = PROMPT | output

    def generate(self, payload: dict[str, str], stats: Stats) -> Draft:
        """No regeneration for unsafe or malformed answers. Never log raw exceptions."""
        for attempt in range(self.retries + 1):
            stats.calls += 1
            try:
                with tracing_context(enabled=False):
                    result = self.chain.invoke(payload)
            except groq.APIError as exc:
                code = getattr(exc, "status_code", 0) or 0
                transient = isinstance(exc, groq.APIConnectionError) or code in (408, 429) or code >= 500
                if transient and attempt < self.retries:
                    stats.retries += 1
                    logger.warning("Transient provider failure. Retry %d", stats.retries)
                    time.sleep(2**attempt)
                    continue
                if code in (401, 403):
                    raise RagError("Groq authentication or access denied.") from None
                if code == 429:
                    raise RagError("Groq rate limit reached.") from None
                if isinstance(exc, groq.APITimeoutError):
                    raise RagError("Groq request timed out.") from None
                if transient:
                    raise RagError("Temporary Groq service or network failure.") from None
                raise RagError("Groq rejected the model, parameters or request.") from None
            except Exception:
                raise RagError("Generation chain failed.") from None
            raw = result["raw"]
            if raw.usage_metadata:
                stats.usage = {k: raw.usage_metadata[k] for k in
                               ("input_tokens", "output_tokens", "total_tokens") if k in raw.usage_metadata}
            if result["parsing_error"] or not isinstance(result["parsed"], Draft):
                raise RagError("Invalid structured response.")
            if raw.response_metadata.get("finish_reason") in ("length", "content_filter"):
                raise RagError("Incomplete generation.")
            return result["parsed"]
        raise RagError("Generation failed.")


