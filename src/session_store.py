"""Redis-backed session store for cross-session conversation memory.

Completely optional: all functions silently no-op when Redis is unavailable (F3).
Session feature activates only when client sends `X-Session-ID` header.
"""
import json
import logging
from typing import Optional

import redis.asyncio as aioredis

from .config import settings

logger = logging.getLogger(__name__)

# Module-level Redis client — lazy-initialized, reset to None on connection failure (F3)
_redis: Optional[aioredis.Redis] = None


async def get_redis() -> Optional[aioredis.Redis]:
    """Return a live Redis client, or None if Redis is unavailable.

    Lazy-initializes on first call. Resets to None after any failure so the
    next request attempts reconnect rather than using a dead connection (F3).
    """
    global _redis
    if _redis is None:
        try:
            _redis = aioredis.from_url(settings.redis_url, decode_responses=True)
            await _redis.ping()
        except Exception as exc:
            logger.warning("Redis unavailable (%s) — session feature disabled", exc)
            _redis = None
    return _redis


def _merge_messages(prior: list[dict], current: list[dict]) -> list[dict]:
    """Merge Redis session history with client-sent messages.

    Uses tail-overlap detection to avoid duplicating turns that opencode already
    includes in its own history payload (F9).

    Algorithm: find longest suffix of `prior` that matches a prefix of `current`;
    prepend only the non-overlapping prior prefix.
    """
    if not prior:
        return current
    for i in range(len(prior), 0, -1):
        if prior[-i:] == current[:i]:
            # prior[-i:] overlaps current[:i] — unique prefix is prior[:-i]
            return prior[:-i] + current
    # No overlap — prepend all prior history
    return prior + current


async def load_session(session_id: str) -> list[dict]:
    """Load prior conversation messages for this session from Redis.

    Returns empty list on any error or cache miss (F3).
    """
    r = await get_redis()
    if not r:
        return []
    try:
        data = await r.get(f"session:{session_id}")
        return json.loads(data) if data else []
    except Exception as exc:
        global _redis
        logger.warning("Redis load_session failed (%s) — resetting client", exc)
        _redis = None  # force reconnect on next call (F3)
        return []


async def save_session(session_id: str, messages: list[dict]) -> None:
    """Save updated conversation history to Redis with TTL.

    Applies summarization and hard-trim if message count exceeds MAX_SESSION_MESSAGES
    to prevent unbounded Redis growth (F6). Silently skips on Redis failure (F3).
    """
    # Import here to avoid module-level circular import
    from .summarizer import maybe_summarize

    r = await get_redis()
    if not r:
        return

    # Compress if over the configured cap (F6)
    if len(messages) > settings.max_session_messages:
        messages = await maybe_summarize(messages)
        # Hard-trim if summarization didn't reduce enough (e.g. model not configured)
        if len(messages) > settings.max_session_messages:
            messages = messages[-settings.max_session_messages:]

    try:
        await r.set(
            f"session:{session_id}",
            json.dumps(messages),
            ex=settings.session_ttl,
        )
    except Exception as exc:
        global _redis
        logger.warning("Redis save_session failed (%s) — resetting client", exc)
        _redis = None  # force reconnect on next call (F3)


async def delete_session(session_id: str) -> None:
    """Delete a session from Redis. Silently skips on Redis failure (F3)."""
    r = await get_redis()
    if not r:
        return
    try:
        await r.delete(f"session:{session_id}")
    except Exception as exc:
        global _redis
        logger.warning("Redis delete_session failed (%s) — resetting client", exc)
        _redis = None  # force reconnect on next call (F3)
