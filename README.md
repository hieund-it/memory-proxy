# Ollama Memory Proxy

OpenAI-compatible FastAPI proxy that adds conversation memory to Ollama. Sits between opencode CLI and Ollama, handling context summarization and optional cross-session persistence via Redis.

```
opencode CLI  ──►  Proxy :8000  ──►  Ollama :11434 (gemma4:e4b)
                       │
                    Redis :6379  (optional — cross-session memory)
```

---

## Prerequisites

| Dependency | Version | Notes |
|---|---|---|
| Python | 3.11+ | Required |
| [Ollama](https://ollama.com) | latest | Must be running with your model pulled |
| Redis | 7+ | **Optional** — only needed for cross-session memory |

```bash
# Pull the model you intend to use
ollama pull gemma4:e4b

# Verify Ollama is running
curl http://localhost:11434/api/tags
```

---

## Installation

```bash
# 1. Clone / navigate to the proxy directory
cd memory-proxy

# 2. Create and activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and configure environment
cp .env.example .env
```

Open `.env` and set **at minimum**:
```dotenv
TOKEN_THRESHOLD=6400   # required — ~80% of your model's context window
                       # gemma4 (8k context) → 6400
                       # gemma4 (32k context) → 25600
```

---

## Running

### Local development

```bash
uvicorn src.main:app --host 127.0.0.1 --port 8000 --reload
```

Or via the built-in entrypoint (uses `PROXY_HOST` from `.env`):
```bash
python -m src.main
```

### Docker Compose (proxy + Redis)

> Ollama must run **natively** on the host for GPU access — not inside Docker.

```bash
docker-compose up --build
```

This starts:
- **Redis** on `127.0.0.1:6379`
- **Proxy** on `127.0.0.1:8000`

---

## Verify It Works

```bash
# Health check
curl http://localhost:8000/health
# → {"status":"ok"}

# List available models
curl http://localhost:8000/v1/models

# Non-streaming chat
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4:e4b",
    "messages": [{"role": "user", "content": "Say hello"}],
    "stream": false
  }'

# Streaming chat
curl -N -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4:e4b",
    "messages": [{"role": "user", "content": "Say hello"}],
    "stream": true
  }'
```

---

## Point opencode CLI at the Proxy

> For a step-by-step walkthrough of the full setup chain, see [docs/deployment-guide.md](docs/deployment-guide.md).

Edit `~/.config/opencode/opencode.json` (opencode uses JSON, not TOML):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "ollama/gemma4:e4b",
  "provider": {
    "ollama": {
      "api": "http://localhost:8000/v1"
    }
  }
}
```

Use the exact model name from `curl http://localhost:11434/api/tags` (e.g. `gemma4:e4b`, not just `gemma4`).

Restart opencode after editing. All requests now flow through the proxy.

---

## Configuration (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `TOKEN_THRESHOLD` | **Yes** | — | Estimated token count that triggers summarization. Set to ~80% of model context window. |
| `OLLAMA_URL` | No | `http://localhost:11434` | Ollama base URL |
| `SUMMARIZE_MODEL` | No | *(disabled)* | Model for summarization. Leave unset to disable the feature entirely. |
| `SUMMARIZE_KEEP_LAST` | No | `5` | Recent messages preserved intact during summarization |
| `REDIS_URL` | No | `redis://localhost:6379` | Redis URL for session persistence |
| `SESSION_TTL` | No | `86400` | Session TTL in seconds (default: 24h) |
| `MAX_SESSION_MESSAGES` | No | `100` | Hard cap on messages stored per session before trim |
| `DEFAULT_SESSION_ID` | No | *(disabled)* | When set, requests with no `X-Session-ID` use this session. Enables cross-session memory for clients like opencode. Requires Redis. |
| `PROXY_HOST` | No | `127.0.0.1` | Bind address (loopback-only by default) |

### Enable Summarization

Uncomment and set in `.env`:
```dotenv
SUMMARIZE_MODEL=gemma4:e4b
```

When a conversation exceeds `TOKEN_THRESHOLD` estimated tokens, the proxy automatically compresses old messages into a single summary system message before forwarding. The last `SUMMARIZE_KEEP_LAST` messages are always kept intact.

---

## Session Memory (Redis)

### Automatic (opencode default)

Set `DEFAULT_SESSION_ID` in `.env` to enable cross-session memory for clients that never send `X-Session-ID` (like opencode):

```dotenv
DEFAULT_SESSION_ID=opencode-default
```

All requests without the header are transparently assigned this session. Requires Redis running.

### Manual (explicit session header)

Send `X-Session-ID` header to persist conversation history across requests:

```bash
# Turn 1
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: my-project" \
  -d '{"model":"gemma4:e4b","messages":[{"role":"user","content":"My name is Hieu"}],"stream":false}'

# Turn 2 — proxy loads prior history from Redis automatically
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: my-project" \
  -d '{"model":"gemma4:e4b","messages":[{"role":"user","content":"What is my name?"}],"stream":false}'

# Clear session
curl -X DELETE http://localhost:8000/v1/sessions/my-project \
  -H "X-Session-ID: my-project"
```

Session IDs: `^[a-zA-Z0-9\-]{1,128}$`. Proxy works identically without the header — no Redis dependency.

---

## Tests

```bash
# Unit tests — no external dependencies needed
pytest tests/ -m "not integration"

# Integration tests — requires Ollama running with gemma4:e4b
pytest tests/ -m integration

# All tests
pytest tests/
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Startup fails with `ValidationError` | `TOKEN_THRESHOLD` not set in `.env` | Add `TOKEN_THRESHOLD=6400` to `.env` |
| `502 Bad Gateway` | Ollama not running | Run `ollama serve` and confirm `curl http://localhost:11434/api/tags` works |
| `504 Gateway Timeout` | Model load takes too long | First request after cold start is slow; retry or increase httpx timeout |
| Session not persisting | Redis not running | Run `docker-compose up redis` or `redis-server` |
| Summarization not triggering | `SUMMARIZE_MODEL` not set | Add `SUMMARIZE_MODEL=gemma4:e4b` to `.env` |

---

## Security

- Proxy binds to `127.0.0.1` only — not exposed to the network
- No authentication — **local development use only**
- Session IDs validated (alphanumeric + hyphens, max 128 chars)
- `DELETE /v1/sessions/{id}` requires matching `X-Session-ID` header
- Unknown request fields stripped before forwarding to Ollama
