"""Integration tests — require Ollama running at OLLAMA_URL with gemma4 available.

Run with: pytest tests/test_proxy_integration.py -m integration
Skip with: pytest tests/ -m "not integration"
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

# Patch settings before app import
os.environ["TOKEN_THRESHOLD"] = "500"
os.environ["OLLAMA_URL"] = os.environ.get("OLLAMA_URL", "http://localhost:11434")

from src.main import app
from src.summarizer import estimate_tokens, maybe_summarize


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_basic_non_streaming_response():
    """POST /v1/chat/completions with stream=False returns a valid OpenAI response."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "model": "gemma4",
            "messages": [{"role": "user", "content": "Reply with the word OK only."}],
            "stream": False,
        }
        resp = await client.post("/v1/chat/completions", json=payload, timeout=60)
    assert resp.status_code == 200
    body = resp.json()
    assert "choices" in body
    assert len(body["choices"]) > 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_basic_streaming_response():
    """POST /v1/chat/completions with stream=True returns SSE content-type."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "model": "gemma4",
            "messages": [{"role": "user", "content": "Say hi."}],
            "stream": True,
        }
        async with client.stream("POST", "/v1/chat/completions", json=payload, timeout=60) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            chunks = []
            async for line in resp.aiter_lines():
                chunks.append(line)
    assert any("data:" in c for c in chunks)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_summarization_triggered_when_model_configured(monkeypatch):
    """maybe_summarize compresses messages when SUMMARIZE_MODEL is set and threshold exceeded."""
    import src.summarizer as summod
    import src.config as cfg

    # Temporarily enable summarization with a low threshold
    monkeypatch.setattr(cfg.settings, "summarize_model", "gemma4")
    monkeypatch.setattr(cfg.settings, "token_threshold", 50)
    monkeypatch.setattr(cfg.settings, "summarize_keep_last", 2)

    # Build messages well above threshold (50 tokens = ~200 chars)
    long_messages = [
        {"role": "user", "content": "x" * 100},
        {"role": "assistant", "content": "y" * 100},
    ] * 5  # 10 messages, ~250 tokens estimated

    result = await maybe_summarize(long_messages)
    # Should be reduced: [summary_system_msg] + last 2
    assert len(result) < len(long_messages)
    assert result[0]["role"] == "system"
    assert "Earlier context:" in result[0]["content"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_missing_model_returns_400():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 400


@pytest.mark.integration
@pytest.mark.asyncio
async def test_list_models_returns_list():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/v1/models", timeout=10)
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert isinstance(body["data"], list)
