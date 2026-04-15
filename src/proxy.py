"""Core proxy: OpenAI-format request → Ollama /v1/chat/completions forwarding.

Handles SSE stream pass-through and non-streaming collection.
All field mapping uses an explicit allowlist to strip unknown client fields (F12).
"""
import json
import logging
from typing import AsyncIterator

import httpx

from .config import settings
from .summarizer import maybe_summarize

logger = logging.getLogger(__name__)

# OpenAI fields forwarded to Ollama /v1/chat/completions (F12: strict allowlist)
_FORWARD_FIELDS = ("temperature", "max_tokens", "top_p")

# OpenAI-compatible SSE error shape for streaming failure responses (M1)
_SSE_ERROR = 'data: {{"error":{{"message":"{msg}","type":"proxy_error","code":"{code}"}}}}\n\ndata: [DONE]\n\n'


def parse_chunk_content(line: str) -> str:
    """Parse one SSE data line from Ollama /v1/chat/completions, return delta text or ''.

    Used by the session layer to capture the assistant reply during streaming.
    """
    line = line.strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        return ""
    try:
        obj = json.loads(line[6:])  # strip "data: " prefix
        return obj["choices"][0]["delta"].get("content", "")
    except (json.JSONDecodeError, KeyError, IndexError):
        return ""


def map_openai_to_ollama(payload: dict) -> dict:
    """Build Ollama /v1/chat/completions payload from strict allowlist.

    Unknown fields (keep_alive, num_ctx, stream_options, etc.) are dropped (F12).
    Messages list is shallow-copied to prevent shared-reference mutation (C1).
    """
    result: dict = {
        "model": payload["model"],
        "messages": list(payload["messages"]),  # copy to prevent mutation (C1)
        "stream": payload.get("stream", False),
    }
    for field in _FORWARD_FIELDS:
        if field in payload:
            result[field] = payload[field]
    return result


async def forward_to_ollama(payload: dict) -> AsyncIterator[str]:
    """Forward OpenAI-format request to Ollama, yield raw SSE chunks.

    Yields OpenAI-shaped error SSE on connection/timeout failure so the streaming
    response closes gracefully rather than dropping the connection silently (M1).
    """
    ollama_payload = map_openai_to_ollama(payload)
    url = f"{settings.ollama_url}/v1/chat/completions"
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", url, json=ollama_payload) as response:
                response.raise_for_status()
                async for chunk in response.aiter_text():
                    yield chunk
    except httpx.ConnectError as exc:
        logger.error("Ollama unreachable during streaming: %s", exc)
        yield _SSE_ERROR.format(msg="Ollama unreachable", code="ollama_unreachable")
    except httpx.TimeoutException as exc:
        logger.error("Ollama timeout during streaming: %s", exc)
        yield _SSE_ERROR.format(msg="Ollama timeout", code="ollama_timeout")
    except httpx.HTTPStatusError as exc:
        logger.error("Ollama upstream error %s during streaming: %s", exc.response.status_code, exc)
        yield _SSE_ERROR.format(msg=f"Upstream error {exc.response.status_code}", code="upstream_error")


async def collect_response(payload: dict) -> dict:
    """Non-streaming: collect full Ollama response and return as dict.

    Re-raises httpx exceptions so the caller in main.py can map them to
    appropriate HTTP error codes without leaking Ollama internals (C2).
    """
    ollama_payload = map_openai_to_ollama(payload)
    url = f"{settings.ollama_url}/v1/chat/completions"
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(url, json=ollama_payload)
        response.raise_for_status()
        return response.json()


async def preprocess_payload(payload: dict) -> dict:
    """Apply pre-forwarding transformations (summarization) and return modified payload."""
    messages = payload.get("messages", [])
    messages = await maybe_summarize(messages)
    return {**payload, "messages": messages}
