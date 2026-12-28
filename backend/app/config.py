from pathlib import Path
from typing import Literal
from ipaddress import ip_address
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8-sig")

    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = Field("openai/gpt-oss-20b", pattern=r"^\S+$")
    llm_temperature: float = Field(0.0, ge=0, le=2)
    llm_max_output_tokens: int = Field(700, ge=64, le=4096)
    llm_timeout_seconds: float = Field(30, gt=0, le=120)
    llm_max_retries: int = Field(2, ge=0, le=3)
    llm_output_method: Literal["json_schema", "json_mode"] = "json_schema"
    rag_input_budget: int = Field(8192, ge=1024, le=120000)
    rag_sources: tuple[str, ...] = ("technical_skills.md",)
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", pattern=r"^\S+$")
    embedding_device: Literal["cpu", "cuda", "mps"] = "cpu"
    embedding_batch_size: int = Field(default=32, ge=1, le=1024)
    normalize_embeddings: bool = True
    chroma_collection_name: str = Field(default="persona_rag", min_length=3, max_length=63,
                                        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*[a-zA-Z0-9]$")
    chroma_db_path: Path = Path("vector_db")
    knowledge_base_path: Path = Path("knowledge_base")

    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)

    retrieval_strategy: Literal["baseline", "enriched", "similarity", "bm25", "mmr", "hybrid", "rerank"] = "hybrid"
    retrieval_top_k: int = Field(5, gt=0)
    retrieval_fetch_k: int = Field(15, gt=0, le=1000)
    max_query_chars: int = Field(512, gt=0)
    cors_allowed_origins: tuple[str, ...] = ()
    chat_max_body_bytes: int = Field(65_536, ge=1024, le=1_048_576)
    chat_max_requests: int = Field(4, ge=1, le=64)
    chat_body_timeout_seconds: float = Field(10.0, gt=0, le=120, allow_inf_nan=False)
    mmr_lambda_mult: float = Field(0.5, ge=0, le=1)
    bm25_k1: float = Field(1.5, gt=0, allow_inf_nan=False)
    bm25_b: float = Field(0.75, ge=0, le=1)
    rrf_constant: int = Field(60, ge=0)
    dense_retrieval_weight: float = Field(0.5, ge=0, le=1)
    sparse_retrieval_weight: float = Field(0.5, ge=0, le=1)
    enable_reranking: bool = False
    reranker_model: str = Field("cross-encoder/ms-marco-MiniLM-L6-v2", pattern=r"^\S+$")
    reranker_top_n: int = Field(10, gt=0)
    max_context_chunks: int = Field(5, gt=0)
    max_context_tokens: int = Field(1500, gt=0)
    min_rerank_score: float | None = Field(None, allow_inf_nan=False)
    min_cosine: float | None = Field(None, ge=-1, le=1)

    @model_validator(mode="after")
    def validate_search(self) -> "Settings":
        if not self.retrieval_top_k <= self.reranker_top_n <= self.retrieval_fetch_k:
            raise ValueError("Require top_k <= reranker_top_n <= fetch_k")
        if self.dense_retrieval_weight + self.sparse_retrieval_weight == 0:
            raise ValueError("At least one positive fusion weight required")
        return self

    @field_validator("cors_allowed_origins")
    @classmethod
    def validate_origins(cls, origins: tuple[str, ...]) -> tuple[str, ...]:
        for origin in origins:
            parsed = urlsplit(origin)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                    or "*" in origin or parsed.username is not None
                    or origin != f"{parsed.scheme}://{parsed.netloc}"):
                raise ValueError("CORS origins must be explicit HTTP(S) origins")
            # Accessing port also validates its value.
            _ = parsed.port
        return origins

    @field_validator("chroma_collection_name")
    @classmethod
    def validate_collection(cls, name: str) -> str:
        """Reject ambiguous collection names before opening a database."""
        if ".." in name:
            raise ValueError("Consecutive periods are invalid")
        try:
            ip_address(name)
        except ValueError:
            return name
        raise ValueError("An IP address cannot be a collection name")

    @model_validator(mode="after")
    def validate_overlap(self) -> "Settings":
        """Ensure a sliding window can advance."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @field_validator("chroma_db_path", "knowledge_base_path")
    @classmethod
    def resolve_path(cls, path: Path) -> Path:
        return (BACKEND_DIR / path).resolve()





