# Deployment & Configuration Guide

Complete setup guide for the full chain: **opencode CLI → Proxy → Ollama**

---

## Architecture Overview

```
opencode CLI
      │
      │  POST /v1/chat/completions  (OpenAI-compatible)
      ▼
Proxy :8000  (FastAPI — memory-proxy)
      │  ├─ Merge Redis session history (if DEFAULT_SESSION_ID is set)
      │  ├─ Summarize if TOKEN_THRESHOLD exceeded
      │  └─ Forward request
      │
      │  POST /v1/chat/completions  (OpenAI-compatible)
      ▼
Ollama :11434
      │  └─ Model: gemma4:e4b / qwen2.5-coder:14b / ...
      ▼
  Response travels back up the same chain
```

---

## Step 1 — Configure Ollama

### 1.1 Verify Ollama is running

```bash
curl http://localhost:11434/api/tags
```

If the connection fails, start Ollama via the tray icon or:
```bash
ollama serve
```

### 1.2 Pull your model

```bash
# Model used in this project
ollama pull gemma4:e4b

# List all available models
ollama list
```

> **Important**: Note the exact model name (e.g. `gemma4:e4b`, not just `gemma4`) — you will need it in Steps 2 and 3.

### 1.3 Verify

```bash
curl http://localhost:11434/api/tags
# → {"models":[{"name":"gemma4:e4b",...}]}
```

---

## Step 2 — Configure the Proxy

### 2.1 Create virtual environment and install dependencies

```bash
cd memory-proxy
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2.2 Create `.env`

```bash
cp .env.example .env
```

Open `.env` and set the following:

```dotenv
# Ollama URL (keep as-is for local setup)
OLLAMA_URL=http://localhost:11434

# REQUIRED: ~80% of your model's context window
# gemma4:e4b (8k context)  → 6400
# gemma4:e4b (32k context) → 25600
TOKEN_THRESHOLD=6400

# Model used for summarization when context grows too long
# Must match the exact name pulled in Step 1
SUMMARIZE_MODEL=gemma4:e4b

# Enable cross-session memory (remembers history across opencode restarts)
# Requires Redis to be running. Remove this line to disable.
DEFAULT_SESSION_ID=opencode-default
```

### 2.3 Start the Proxy

**Option 1 — Local dev (recommended):**
```bash
# Run from the memory-proxy/ directory
.venv\Scripts\python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000 --reload
```

**Option 2 — Docker Compose (proxy + Redis together):**
```bash
# Ollama must run natively on the host for GPU access — not inside Docker
docker-compose up --build
```

> Docker Compose automatically starts Redis (`:6379`) and Proxy (`:8000`). When using Docker, `OLLAMA_URL=http://host.docker.internal:11434` is already set in `docker-compose.yml`.

### 2.4 Verify the Proxy

```bash
# Health check
curl http://localhost:8000/health
# → {"status":"ok"}

# Confirm proxy can reach Ollama
curl http://localhost:8000/v1/models
# → {"object":"list","data":[{"id":"gemma4:e4b",...}]}

# Basic chat test
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma4:e4b","messages":[{"role":"user","content":"hello"}],"stream":false}'
```

---

## Step 3 — Configure opencode CLI

### 3.1 Locate the config file

opencode uses **JSON**, not TOML. The file is at:

| OS | Path |
|---|---|
| Windows | `%USERPROFILE%\.config\opencode\opencode.json` |
| macOS/Linux | `~/.config/opencode/opencode.json` |

### 3.2 Point the provider at the Proxy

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

> **Important**: Use the exact model name from `ollama list` (e.g. `gemma4:e4b`, not `gemma4`).

### 3.3 Restart opencode

Close and reopen opencode to pick up the new config.

### 3.4 Verify end-to-end

Send a message in opencode. The proxy terminal should log:

```
INFO     src.main: Ollama Memory Proxy starting — upstream=http://localhost:11434 ...
INFO     uvicorn.access: POST /v1/chat/completions 200
```

---

## Step 4 — Enable Cross-Session Memory (optional)

Cross-session memory lets the proxy remember conversation history across opencode restarts. Requires Redis.

### 4.1 Start Redis

```bash
# If using Docker Compose — Redis is already running
docker-compose up redis -d

# Or run Redis standalone
docker run -d -p 127.0.0.1:6379:6379 redis:7-alpine
```

### 4.2 Set DEFAULT_SESSION_ID in `.env`

```dotenv
DEFAULT_SESSION_ID=opencode-default
```

This makes all requests from opencode (which never sends `X-Session-ID`) use a shared persistent session automatically.

### 4.3 Verify session persistence

```bash
# Turn 1
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma4:e4b","messages":[{"role":"user","content":"My name is Hieu"}],"stream":false}'

# Restart the proxy, then send Turn 2 — proxy still remembers from Redis
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma4:e4b","messages":[{"role":"user","content":"What is my name?"}],"stream":false}'
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `502 Bad Gateway` | Ollama not running | Run `ollama serve`, verify `curl http://localhost:11434/api/tags` |
| `ValidationError` on proxy start | `.env` missing `TOKEN_THRESHOLD` | Add `TOKEN_THRESHOLD=6400` to `.env` |
| `504 Gateway Timeout` | Model cold-start is slow | Wait and retry, or increase timeout in `proxy.py` |
| opencode not using proxy | Wrong config or not restarted | Check `opencode.json` has `"api": "http://localhost:8000/v1"` |
| Proxy forgets previous turns | Redis not running or missing `DEFAULT_SESSION_ID` | Start Redis, add `DEFAULT_SESSION_ID=opencode-default` to `.env` |
| Model not found | Wrong model name | Use exact name from `ollama list` (e.g. `gemma4:e4b`) |
| Docker: proxy can't reach Ollama | `localhost` inside container ≠ host | Already fixed in `docker-compose.yml`: uses `host.docker.internal:11434` |
