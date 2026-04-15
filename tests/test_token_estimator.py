"""Unit tests for estimate_tokens() — no external dependencies."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.summarizer import estimate_tokens


def test_empty_messages_returns_zero():
    assert estimate_tokens([]) == 0


def test_short_message_under_typical_threshold():
    msgs = [{"role": "user", "content": "hello"}]
    assert estimate_tokens(msgs) < 500


def test_long_message_over_threshold():
    # 25000 chars / 4 = 6250 estimated tokens
    msgs = [{"role": "user", "content": "x" * 25000}]
    assert estimate_tokens(msgs) > 6000


def test_multiple_messages_accumulate():
    msgs = [
        {"role": "user", "content": "a" * 400},
        {"role": "assistant", "content": "b" * 400},
    ]
    # 800 chars / 4 = 200 tokens
    assert estimate_tokens(msgs) == 200


def test_message_missing_content_key():
    # Messages without 'content' should not raise
    msgs = [{"role": "system"}, {"role": "user", "content": "hi"}]
    assert estimate_tokens(msgs) >= 0


def test_heuristic_ratio():
    msgs = [{"role": "user", "content": "a" * 4000}]
    assert estimate_tokens(msgs) == 1000
