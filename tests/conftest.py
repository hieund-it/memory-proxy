"""Shared pytest fixtures for memory-proxy tests."""
import os
import pytest

# Ensure TOKEN_THRESHOLD is set before config module is imported
os.environ.setdefault("TOKEN_THRESHOLD", "500")
os.environ.setdefault("OLLAMA_URL", "http://localhost:11434")
os.environ.setdefault("SUMMARIZE_MODEL", "")  # disabled by default in tests
