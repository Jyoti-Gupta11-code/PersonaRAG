from unittest.mock import patch

import httpx
from groq import APIConnectionError

from scripts.test_groq import main


def test_missing_key(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "")
    with patch("scripts.test_groq.ChatGroq") as client:
        assert main() == 1
        client.assert_not_called()
    assert "GROQ_API_KEY" in capsys.readouterr().out


def test_connection_error(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "mock-value")
    with patch("scripts.test_groq.ChatGroq") as client:
        request = httpx.Request("POST", "https://example.invalid")
        client.return_value.invoke.side_effect = APIConnectionError(request=request)
        assert main() == 1
    assert "Could not reach Groq" in capsys.readouterr().out
