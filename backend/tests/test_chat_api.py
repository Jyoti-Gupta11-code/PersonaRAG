from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas.rag_response import RagError, Response, Source


@pytest.fixture
def chat_api():
    service = Mock()
    factory = Mock(return_value=service)
    settings = Settings(
        _env_file=None, max_query_chars=40,
        cors_allowed_origins=("http://localhost:5173",),
    )
    with TestClient(create_app(settings, service_factory=factory)) as client:
        yield client, service
    factory.assert_called_once_with(settings)


def test_cited_answer_and_service_reuse(chat_api):
    client, service = chat_api
    question = "What language does the sample use?"
    response = Response(
        answer="The sample uses Python.",
        status="answered",
        citations=[Source(citation_id="S1", file_name="sample.md", chunk_id="0" * 64)],
        warnings=["Synthetic example"],
    )
    service.ask.return_value = response
    assert client.get("/ready").json() == {"status": "ready"}
    for _ in range(2):
        result = client.post("/chat", json={"question": question})
        assert result.status_code == 200
        assert result.json() == response.model_dump(mode="json")
    assert service.ask.call_count == 2
    service.ask.assert_called_with(question)


@pytest.mark.parametrize("status", ["partially_answered", "insufficient_evidence", "privacy_restricted"])
def test_normal_rag_outcomes(chat_api, status):
    client, service = chat_api
    service.ask.return_value = Response(answer="Additional evidence is unavailable.", status=status,
                                        unsupported_parts=["Sample date"])
    result = client.post("/chat", json={"question": "What date?"})
    assert result.status_code == 200
    assert result.json() == service.ask.return_value.model_dump(mode="json")


@pytest.mark.parametrize("body", [
    {}, {"question": "   "}, {"question": 123}, {"question": None},
    {"question": "x" * 41}, {"question": "Sample\x00 text"},
    {"question": "Example", "private": "PRIVATE_SENTINEL"},
])
def test_invalid_question_is_not_echoed(chat_api, body):
    client, service = chat_api
    result = client.post("/chat", json=body)
    assert result.status_code == 422
    assert "PRIVATE_SENTINEL" not in result.text
    service.ask.assert_not_called()


def test_invalid_json_is_not_echoed(chat_api):
    client, service = chat_api
    result = client.post("/chat", content='{"question":"PRIVATE_SENTINEL', headers={
        "Content-Type": "application/json",
    })
    assert result.status_code == 422
    assert "PRIVATE_SENTINEL" not in result.text
    service.ask.assert_not_called()


def test_startup_failure_keeps_diagnostics_available(caplog):
    factory = Mock(side_effect=RuntimeError("PRIVATE_SENTINEL"))
    with TestClient(create_app(Settings(_env_file=None), service_factory=factory)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        for result in (client.get("/ready"), client.post("/chat", json={"question": "Example"})):
            assert result.status_code == 503
            assert result.json() == {"detail": "Chat service unavailable."}
    assert "PRIVATE_SENTINEL" not in caplog.text


@pytest.mark.parametrize(("failure", "status"), [
    (RagError("PRIVATE_SENTINEL"), 502), (RuntimeError("PRIVATE_SENTINEL"), 500),
])
def test_operational_errors_are_sanitized(chat_api, caplog, failure, status):
    client, service = chat_api
    service.ask.side_effect = failure
    result = client.post("/chat", json={"question": "Example"})
    assert result.status_code == status
    assert "PRIVATE_SENTINEL" not in result.text
    assert "PRIVATE_SENTINEL" not in caplog.text


def test_cors_preflight(chat_api):
    client, _ = chat_api
    for origin, status in (("http://localhost:5173", 200), ("https://unlisted.example", 400)):
        response = client.options("/chat", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert response.status_code == status
        assert response.headers.get("access-control-allow-origin") == (origin if status == 200 else None)


def test_swagger_examples(chat_api):
    client, _ = chat_api
    assert client.get("/docs").status_code == 200
    operation = client.get("/openapi.json").json()["paths"]["/chat"]["post"]
    for code in ("200", "422", "502", "503", "500"):
        assert "example" in operation["responses"][code]["content"]["application/json"]


def test_follow_up_retrieves_using_named_topic(chat_api):
    client, service = chat_api
    service.ask.return_value = Response(
        answer="The sample uses Python.", status="answered",
        citations=[Source(citation_id="S1", file_name="sample.md", chunk_id="0" * 64)],
    )
    result = client.post("/chat", json={
        "question": "Which tools did that project use?",
        "history": ["What is Sample Atlas?"],
    })
    assert result.status_code == 200
    assert result.json()["citations"][0]["citation_id"] == "S1"
    service.ask.assert_called_once_with("Which tools did Sample Atlas use?")


@pytest.mark.parametrize("history", [
    [], ["What is Project A and Project B?"], ["What is Project A?", "What is Project B?"],
    ["What is gsk_examplecredential?"],
])
def test_follow_up_with_unclear_or_unsafe_context(chat_api, history):
    client, service = chat_api
    result = client.post("/chat", json={"question": "Which tools did that project use?", "history": history})
    assert result.status_code == 200
    assert "Which project" in result.json()["answer"]
    service.ask.assert_not_called()


def test_history_is_bounded_and_not_echoed(chat_api):
    client, service = chat_api
    result = client.post("/chat/stream", json={"question": "Example", "history": ["PRIVATE_SENTINEL"] * 5})
    assert result.status_code == 422
    assert "PRIVATE_SENTINEL" not in result.text
    service.ask.assert_not_called()


def test_stream_progress_then_validated_answer(chat_api):
    client, service = chat_api
    service.ask.return_value = Response(answer="Python.", status="answered")
    result = client.post("/chat/stream", json={"question": "Example"})
    assert result.status_code == 200
    assert result.headers["content-type"].startswith("text/event-stream")
    assert result.text.startswith("event: progress\n")
    assert "\n\nevent: answer\n" in result.text
    assert '"answer": "Python."' in result.text


def test_stream_failure_is_sanitized(chat_api):
    client, service = chat_api
    service.ask.side_effect = RagError("PRIVATE_SENTINEL")
    result = client.post("/chat/stream", json={"question": "Example"})
    assert "event: error\ndata: {\"status\": 502}" in result.text
    assert "event: answer" not in result.text
    assert "PRIVATE_SENTINEL" not in result.text
