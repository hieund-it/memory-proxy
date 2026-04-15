"""FastAPI application entry point.

Exposes:
  GET    /health                      — liveness probe
  POST   /v1/chat/completions         — OpenAI-compatible chat, streaming + non-streaming
  GET    /v1/models                   — list available Ollama models
  DELETE /v1/sessions/{session_id}    — clear a Redis session (F11)

Session feature activates only when client sends X-Session-ID header.
Proxy works identically without the header — no Redis dependency at runtime.
"""
import logging
import re
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import settings
from .proxy import collect_response, forward_to_ollama, parse_chunk_content, preprocess_payload
from .session_store import _merge_messages, delete_session, load_session, save_session

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Allowlist regex for X-Session-ID header value (F4)
_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9\-]{1,128}$")


def _extract_session_id(request: Request) -> Optional[str]:
    """Extract and validate X-Session-ID header.

    Returns the session ID string if present and valid.
    Falls back to settings.default_session_id when header is absent and a default is configured.
    Raises HTTPException 400 if the header is present but malformed (F4).
    Returns None when header is absent and no default is configured (session feature disabled).
    """
    raw = request.headers.get("X-Session-ID")
    if raw is None:
        # Fall back to configured default so clients like opencode (which never send the
        # header) still benefit from cross-session memory when DEFAULT_SESSION_ID is set.
        return settings.default_session_id
    if not _SESSION_ID_RE.fullmatch(raw):
        raise HTTPException(status_code=400, detail="Invalid X-Session-ID format")
    return raw


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Ollama Memory Proxy starting — upstream=%s host=%s threshold=%s tokens summarize_model=%s",
        settings.ollama_url,
        settings.proxy_host,
        settings.token_threshold,
        settings.summarize_model or "disabled",
    )
    yield
    logger.info("Ollama Memory Proxy stopped")


app = FastAPI(title="Ollama Memory Proxy", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, background_tasks: BackgroundTasks):
    # 1. Parse JSON body
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid_json"}, status_code=400)

    if "model" not in payload or "messages" not in payload:
        return JSONResponse({"error": "missing_required_fields: model, messages"}, status_code=400)

    # 2. Extract and validate session ID (F4)
    try:
        session_id = _extract_session_id(request)
    except HTTPException as exc:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    # 3. Merge Redis session history into request messages
    if session_id:
        prior = await load_session(session_id)
        if prior:
            merged = _merge_messages(prior, payload.get("messages", []))
            payload = {**payload, "messages": merged}

    # 4. Summarize if threshold exceeded
    try:
        payload = await preprocess_payload(payload)
    except Exception as exc:
        logger.error("Pre-processing failed: %s", exc)
        return JSONResponse({"error": "preprocessing_error"}, status_code=500)

    # Keep reference to the final (post-merge + post-summarize) messages for session save
    final_messages = payload.get("messages", [])

    # 5. Stream path
    if payload.get("stream", False):
        captured_chunks: list[str] = []

        async def streaming_gen():
            async for chunk in forward_to_ollama(payload):
                # Capture delta text line-by-line for session persistence
                for line in chunk.splitlines():
                    content = parse_chunk_content(line)
                    if content:
                        captured_chunks.append(content)
                yield chunk

        if session_id:
            # BackgroundTask runs after response is fully sent — by then captured_chunks
            # is fully populated. Decouples save from stream lifetime (F2).
            async def save_after_stream():
                reply = "".join(captured_chunks)
                if reply:
                    updated = final_messages + [{"role": "assistant", "content": reply}]
                    await save_session(session_id, updated)

            background_tasks.add_task(save_after_stream)

        return StreamingResponse(
            streaming_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=background_tasks,
        )

    # 6. Non-streaming path
    try:
        result = await collect_response(payload)
    except httpx.ConnectError:
        return JSONResponse({"error": "ollama_unreachable"}, status_code=502)
    except httpx.TimeoutException:
        return JSONResponse({"error": "ollama_timeout"}, status_code=504)
    except httpx.HTTPStatusError as exc:
        logger.error("Ollama upstream error %s: %s", exc.response.status_code, exc)
        return JSONResponse({"error": "upstream_error"}, status_code=exc.response.status_code)

    # Save session synchronously for non-streaming (response already complete)
    if session_id:
        try:
            reply = (
                result.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if reply:
                updated = final_messages + [{"role": "assistant", "content": reply}]
                await save_session(session_id, updated)
        except Exception as exc:
            logger.warning("Non-streaming session save failed: %s", exc)

    return JSONResponse(result)


@app.get("/v1/models")
async def list_models():
    """Return available Ollama models in OpenAI-compatible format."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{settings.ollama_url}/api/tags")
            resp.raise_for_status()
            tags = resp.json()
            models = [
                {"id": m.get("name", "unknown"), "object": "model", "created": 0, "owned_by": "ollama"}
                for m in tags.get("models", [])
                if m.get("name")
            ]
            return {"object": "list", "data": models}
    except httpx.ConnectError:
        return JSONResponse({"error": "ollama_unreachable"}, status_code=502)
    except httpx.TimeoutException:
        return JSONResponse({"error": "ollama_timeout"}, status_code=504)


@app.delete("/v1/sessions/{session_id}")
async def delete_session_route(session_id: str, request: Request):
    """Clear a session from Redis.

    Requires the X-Session-ID header to match the path param — prevents
    unauthenticated cross-session deletion (F11).
    """
    header_id = request.headers.get("X-Session-ID")
    if header_id != session_id:
        raise HTTPException(status_code=403, detail="X-Session-ID header must match path session_id")
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise HTTPException(status_code=400, detail="Invalid session_id format")
    await delete_session(session_id)
    return {"deleted": True}


if __name__ == "__main__":
    import uvicorn
    # Enforce loopback binding from config — not left to operator convention (H1)
    uvicorn.run("src.main:app", host=settings.proxy_host, port=8000, reload=False)
