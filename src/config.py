from pydantic import Field
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Ollama backend URL
    ollama_url: str = "http://localhost:11434"
    # Redis URL (used by post-MVP session layer)
    redis_url: str = "redis://localhost:6379"
    # Required: max estimated tokens before summarization triggers (must be > 0)
    token_threshold: int = Field(..., gt=0)
    # Session TTL in seconds (post-MVP)
    session_ttl: int = 86400
    # Keep last N messages intact during summarization
    summarize_keep_last: int = 5
    # If None, summarization is disabled (opt-in)
    summarize_model: Optional[str] = None
    # Proxy bind host — defaults to loopback only (security: F1)
    proxy_host: str = "127.0.0.1"
    # Hard cap on messages stored per Redis session before compression/trim (F6)
    max_session_messages: int = 100
    # When set, requests without X-Session-ID use this session for cross-session memory.
    # Requires Redis. Allows opencode (which never sends X-Session-ID) to persist history.
    default_session_id: Optional[str] = None

    model_config = {"env_file": ".env"}


settings = Settings()
