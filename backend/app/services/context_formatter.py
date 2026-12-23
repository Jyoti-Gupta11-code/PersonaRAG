"""Serialize complete untrusted passages as JSON data, never template code."""
import json
from app.config import Settings
from app.prompts.rag_prompt import PROMPT
from app.schemas.rag_response import Draft, RagError, Stats
from app.services.context_builder import estimate_tokens


def format_context(question: str, items: list[dict], settings: Settings, stats: Stats) -> tuple[dict, dict]:
    """Keep provenance local. Reserve space for schema, wrapper and completion."""
    records = {}
    blocks = []
    payload = {"question": json.dumps(question, ensure_ascii=False), "context": "[]"}
    schema = json.dumps(Draft.model_json_schema())
    for item in items:
        label = f"S{len(records)+1}"
        block = {"id": label, "content": item["text"]}
        candidate = json.dumps([*blocks, block], ensure_ascii=False)
        prompt = PROMPT.format(question=payload["question"], context=candidate)
        size = estimate_tokens(prompt + schema) + 256
        if size > settings.rag_input_budget or len((prompt+schema).encode()) + 1024 + settings.llm_max_output_tokens > 131072:
            continue
        blocks.append(block)
        records[label] = item
        payload["context"] = candidate
        stats.estimated_input = size
    if items and not records:
        raise RagError("Prompt budget too small for a complete passage.")
    stats.evidence_count = len(records)
    return payload, records
