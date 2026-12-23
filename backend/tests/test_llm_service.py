"""Check bounded retry ownership with SDK exceptions and a fake chain."""
from unittest.mock import Mock
import httpx
import groq
import pytest
from app.schemas.rag_response import Draft, RagError, Stats
from app.services.llm_service import LLMService


@pytest.mark.parametrize("code,attempts", [(400,1),(401,1),(403,1),(429,3),(500,3),(408,3),(0,3)])
def test_retries(monkeypatch,caplog,code,attempts):
    monkeypatch.setattr("app.services.llm_service.time.sleep",lambda _:None)
    request=httpx.Request("POST","https://example.invalid")
    problem=groq.APIStatusError("PRIVATE_SENTINEL",response=httpx.Response(code,request=request),
                                body=None) if code else groq.APITimeoutError(request=request)
    service=LLMService.__new__(LLMService)
    service.chain=Mock()
    service.chain.invoke.side_effect=problem
    service.retries=2
    stats=Stats()
    with pytest.raises(RagError) as error:
        service.generate({},stats)
    assert stats.calls==attempts and stats.retries==attempts-1
    assert "PRIVATE_SENTINEL" not in caplog.text+str(error.value)


def test_parsing_failure():
    service=LLMService.__new__(LLMService)
    service.chain=Mock()
    service.retries=2
    service.chain.invoke.return_value=dict(raw=Mock(usage_metadata={"total_tokens":60}),
                                           parsed=None,parsing_error=True)
    stats=Stats()
    with pytest.raises(RagError,match="structured"):
        service.generate({},stats)
    assert stats.usage=={"total_tokens":60} and stats.calls==1
