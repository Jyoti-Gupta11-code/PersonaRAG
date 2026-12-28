"""FastAPI entry point for the existing RAG pipeline."""

import logging
import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager
from threading import Event, Lock
from typing import Annotated, Protocol

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from app.chat_limits import ChatLimits
from app.config import Settings
from app.schemas.rag_response import RagError, Response
from app.services.follow_up import resolve
from app.services.query_processor import normalize
from app.services.rag_service import create_service

logger = logging.getLogger(__name__)
INVALID_QUESTION = "Provide a nonblank question within the configured length limit."
UNAVAILABLE = "Chat service unavailable."
RAG_FAILURE = "Chat could not generate a verified response."
INTERNAL_ERROR = "Unexpected chat error."


class ChatService(Protocol):
    def ask(self, question: str) -> Response: ...


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(
        min_length=1,
        description="A nonblank question up to MAX_QUERY_CHARS characters.",
        examples=["What language does the sample project use?"],
    )
    history: list[Annotated[str, Field(min_length=1, max_length=2048)]] = Field(
        default_factory=list, max_length=4,
        description="Up to four recent user questions, oldest first.",
    )


class APIError(BaseModel):
    detail: str


def get_chat_service(request: Request) -> ChatService:
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)
    return service


def create_app(
    settings: Settings | None = None,
    *,
    service_factory: Callable[[Settings], ChatService] = create_service,
) -> FastAPI:
    if settings is None:
        try:
            settings = Settings()
        except (ValidationError, ValueError):
            logger.error("Invalid API configuration.")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.chat_service = None
        if settings is not None:
            try:
                application.state.chat_service = await run_in_threadpool(service_factory, settings)
            except Exception:
                logger.error("Chat service initialization failed.")
        try:
            yield
        finally:
            application.state.chat_service = None

    application = FastAPI(title="Personal RAG Chatbot", lifespan=lifespan)
    # The shared encoder and provider are called serially within this process.
    chat_lock = Lock()
    if settings is not None:
        application.add_middleware(
            ChatLimits, max_bytes=settings.chat_max_body_bytes,
            max_requests=settings.chat_max_requests, read_seconds=settings.chat_body_timeout_seconds,
        )
    if settings is not None and settings.cors_allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_allowed_origins),
            allow_methods=["POST"],
            allow_headers=["Content-Type"],
        )

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError) -> JSONResponse:
        # FastAPI's default validation response can echo submitted private text.
        return JSONResponse(status_code=422, content={"detail": INVALID_QUESTION})

    @application.get("/")
    def root() -> dict[str, str]:
        return {"message": "Personal RAG Chatbot API"}

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready", responses={503: {"model": APIError}})
    def ready(request: Request) -> dict[str, str]:
        get_chat_service(request)
        return {"status": "ready"}

    def validate_question(body: ChatRequest) -> None:
        if settings is None:
            raise HTTPException(status_code=503, detail=UNAVAILABLE)
        try:
            normalize(body.question, settings.max_query_chars)
        except ValueError:
            raise HTTPException(status_code=422, detail=INVALID_QUESTION) from None

    def answer_question(body: ChatRequest, service: ChatService, cancelled: Event | None = None) -> Response:
        assert settings is not None
        question = resolve(
            body.question, body.history, settings.max_query_chars,
            settings.groq_api_key.get_secret_value(),
        )
        if question is None:
            return Response(
                answer="Which project or topic do you mean? Please name it in your question.",
                status="insufficient_evidence",
            )
        if not chat_lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="Chat is busy. Try again shortly.")
        try:
            if cancelled is not None and cancelled.is_set():
                raise RagError(UNAVAILABLE)
            return Response.model_validate(service.ask(question))
        except RagError:
            logger.warning("Chat request failed in the RAG pipeline.")
            raise HTTPException(status_code=502, detail=RAG_FAILURE) from None
        except Exception:
            logger.error("Unexpected chat request failure.")
            raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from None
        finally:
            chat_lock.release()

    def sse(event: str, data: object) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    @application.post("/chat/stream", response_class=StreamingResponse, responses={
        200: {"content": {"text/event-stream": {}}},
        422: {"model": APIError},
        503: {"model": APIError},
    })
    async def chat_stream(
        body: ChatRequest,
        service: Annotated[ChatService, Depends(get_chat_service)],
    ) -> StreamingResponse:
        validate_question(body)

        async def events():
            cancelled = Event()
            task = asyncio.create_task(run_in_threadpool(answer_question, body, service, cancelled))
            try:
                yield sse("progress", {"stage": "working"})
                while not task.done():
                    if not (await asyncio.wait({task}, timeout=5))[0]:
                        yield ": keep-alive\n\n"
                result = task.result()
                yield sse("answer", result.model_dump(mode="json"))
            except HTTPException as error:
                yield sse("error", {"status": error.status_code})
            finally:
                cancelled.set()
                task.cancel()

        return StreamingResponse(events(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })

    @application.post(
        "/chat",
        response_model=Response,
        responses={
            200: {"content": {"application/json": {"example": {
                "answer": "The sample project uses Python.",
                "status": "answered",
                "citations": [{
                    "citation_id": "S1",
                    "file_name": "sample_project.md",
                    "chunk_id": "0" * 64,
                    "title": "Sample project",
                }],
                "unsupported_parts": [],
                "warnings": [],
            }}}},
            **{
                code: {"model": APIError, "content": {"application/json": {"example": {"detail": message}}}}
                for code, message in (
                    (422, INVALID_QUESTION), (503, UNAVAILABLE),
                    (502, RAG_FAILURE), (500, INTERNAL_ERROR),
                )
            },
        },
    )
    def chat(
        body: ChatRequest,
        service: Annotated[ChatService, Depends(get_chat_service)],
    ) -> Response:
        validate_question(body)
        return answer_question(body, service)

    return application


app = create_app()
