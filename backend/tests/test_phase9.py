"""Synthetic end-to-end RAG regressions and chat admission checks."""

import asyncio
from threading import Event, Thread
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.chat_limits import ChatLimits
from app.config import Settings
from app.main import create_app
from app.schemas.rag_response import Claim, Draft, Response
from app.services.context_builder import Hit
from app.services.rag_service import RAGService


@pytest.mark.parametrize(("case", "question", "history", "expected"), [
    ("follow-up", "Which language did that project use?", ["What is Sample Atlas?"], "answered"),
    ("ambiguous", "Which language did that project use?", ["What is Atlas?", "What is Beacon?"],
     "insufficient_evidence"),
    ("missing", "What language is supported?", [], "insufficient_evidence"),
    ("unapproved", "What language is supported?", [], "insufficient_evidence"),
    ("private", "What is the candidate's private email?", [], "privacy_restricted"),
    ("bad citation", "What language is supported?", [], "error"),
])
def test_synthetic_answer_regressions(case, question, history, expected):
    settings = Settings(_env_file=None, rag_sources=("atlas.md",))
    retriever, generator = Mock(), Mock()
    evidence = "Sample Atlas uses Python as its programming language."
    filename = "unapproved.md" if case == "unapproved" else "atlas.md"
    retriever.search.return_value = [] if case == "missing" else [
        Hit("a" * 64, evidence, {"source": filename, "file_name": filename, "page_number": 1},
            1, "hybrid", "RRF", .1),
    ]
    generator.generate.return_value = Draft(
        status="answered",
        claims=[Claim(text="Sample Atlas uses Python.", quote=evidence,
                      citation="S2" if case == "bad citation" else "S1")],
        unsupported_parts=[],
    )
    service = RAGService(settings, retriever, generator)
    with TestClient(create_app(settings, service_factory=lambda _: service)) as client:
        reply = client.post("/chat", json={"question": question, "history": history})
    if expected == "error":
        assert reply.status_code == 502
        assert evidence not in reply.text
    else:
        assert reply.status_code == 200
        assert reply.json()["status"] == expected
    if case == "follow-up":
        retriever.search.assert_called_once_with("Which language did Sample Atlas use?")
        assert reply.json()["citations"][0]["file_name"] == "atlas.md"
    elif case in {"ambiguous", "private"}:
        retriever.search.assert_not_called()
    if case not in {"follow-up", "bad citation"}:
        generator.generate.assert_not_called()


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_large_body_rejected_with_cors(path):
    settings = Settings(_env_file=None, chat_max_body_bytes=1024,
                        cors_allowed_origins=("http://127.0.0.1:5173",))
    service = Mock()
    with TestClient(create_app(settings, service_factory=lambda _: service)) as client:
        result = client.post(path, json={"question": "x" * 1024}, headers={"Origin": "http://127.0.0.1:5173"})
        assert result.status_code == 413
        assert result.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
        service.ask.assert_not_called()


@pytest.mark.parametrize("slow", [False, True])
def test_chunked_body_is_bounded_without_length_header(slow):
    async def scenario():
        downstream = Mock()
        middleware = ChatLimits(downstream, max_bytes=12, max_requests=1, read_seconds=.01)
        scope = {"type": "http", "method": "POST", "path": "/chat/stream", "headers": []}
        chunks = iter([b"abcdefgh", b"ijklmnop"])
        messages = []

        async def receive():
            if slow:
                await asyncio.sleep(1)
            return {"type": "http.request", "body": next(chunks), "more_body": True}

        async def send(message):
            messages.append(message)

        await middleware(scope, receive, send)
        assert messages[0]["status"] == (408 if slow else 413)
        downstream.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("slots", [1, 2])
def test_busy_requests_are_rejected_and_capacity_recovers(slots):
    settings = Settings(_env_file=None, chat_max_requests=slots)
    entered, release = Event(), Event()
    result = Response(answer="Synthetic reply.", status="answered")

    def answer(_question):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("test timed out")
        return result

    service = Mock()
    service.ask.side_effect = answer
    replies = []
    with TestClient(create_app(settings, service_factory=lambda _: service)) as client:
        worker = Thread(target=lambda: replies.append(client.post("/chat", json={"question": "Atlas"})))
        worker.start()
        try:
            assert entered.wait(5)
            assert client.post("/chat", json={"question": "Beacon"}).status_code == 429
            streamed = client.post("/chat/stream", json={"question": "Beacon"})
            if slots == 1:
                assert streamed.status_code == 429
            else:
                assert streamed.status_code == 200
                assert 'event: error\ndata: {"status": 429}' in streamed.text
            assert client.get("/health").status_code == 200
        finally:
            release.set()
            worker.join(5)
        assert replies[0].status_code == 200
        assert client.post("/chat", json={"question": "Third"}).status_code == 200
        assert service.ask.call_count == 2
