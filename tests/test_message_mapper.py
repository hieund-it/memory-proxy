"""Unit tests for map_openai_to_ollama() — no external dependencies."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.proxy import map_openai_to_ollama


def _base_payload(**kwargs):
    return {"model": "gemma4", "messages": [{"role": "user", "content": "hi"}], **kwargs}


def test_required_fields_present():
    result = map_openai_to_ollama(_base_payload())
    assert "model" in result
    assert "messages" in result
    assert "stream" in result


def test_stream_defaults_to_false():
    result = map_openai_to_ollama(_base_payload())
    assert result["stream"] is False


def test_stream_true_forwarded():
    result = map_openai_to_ollama(_base_payload(stream=True))
    assert result["stream"] is True


def test_temperature_forwarded():
    result = map_openai_to_ollama(_base_payload(temperature=0.7))
    assert result["temperature"] == 0.7


def test_max_tokens_forwarded():
    result = map_openai_to_ollama(_base_payload(max_tokens=512))
    assert result["max_tokens"] == 512


def test_top_p_forwarded():
    result = map_openai_to_ollama(_base_payload(top_p=0.9))
    assert result["top_p"] == 0.9


def test_unknown_field_keep_alive_stripped():
    """F12: keep_alive must not appear in mapped output."""
    result = map_openai_to_ollama(_base_payload(keep_alive="5m"))
    assert "keep_alive" not in result


def test_unknown_field_num_ctx_stripped():
    """F12: num_ctx must not appear in mapped output."""
    result = map_openai_to_ollama(_base_payload(num_ctx=4096))
    assert "num_ctx" not in result


def test_stream_options_stripped():
    result = map_openai_to_ollama(_base_payload(stream_options={"include_usage": True}))
    assert "stream_options" not in result


def test_messages_content_preserved():
    """Messages are copied (not aliased) but content is preserved unchanged (C1)."""
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    result = map_openai_to_ollama({"model": "gemma4", "messages": messages})
    assert result["messages"] == messages   # same content
    assert result["messages"] is not messages  # but a new list (copy, not alias)


def test_no_optional_fields_when_absent():
    """No temperature/max_tokens/top_p keys if not in input."""
    result = map_openai_to_ollama(_base_payload())
    assert "temperature" not in result
    assert "max_tokens" not in result
    assert "top_p" not in result
