"""Unit tests for _merge_messages() — tail-overlap deduplication (F9).

No external dependencies required.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.session_store import _merge_messages


def _msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def test_empty_prior_returns_current():
    current = [_msg("user", "hello")]
    assert _merge_messages([], current) == current


def test_no_overlap_prepends_all_prior():
    prior = [_msg("user", "a"), _msg("assistant", "b")]
    current = [_msg("user", "c")]
    result = _merge_messages(prior, current)
    assert result == prior + current


def test_full_overlap_returns_current_only():
    """When opencode resends exact same history, no duplication."""
    shared = [_msg("user", "q1"), _msg("assistant", "a1")]
    result = _merge_messages(shared, shared)
    assert result == shared


def test_partial_overlap_deduplicates_correctly():
    """Prior has 3 turns, client resends last 2 + adds new turn."""
    prior = [
        _msg("user", "q1"), _msg("assistant", "a1"),
        _msg("user", "q2"), _msg("assistant", "a2"),
    ]
    current = [
        _msg("user", "q2"), _msg("assistant", "a2"),
        _msg("user", "q3"),
    ]
    result = _merge_messages(prior, current)
    expected = [
        _msg("user", "q1"), _msg("assistant", "a1"),
        _msg("user", "q2"), _msg("assistant", "a2"),
        _msg("user", "q3"),
    ]
    assert result == expected


def test_no_duplicate_turns_when_client_sends_full_history():
    """Client sends entire conversation — prior fully overlaps."""
    prior = [_msg("user", "q1"), _msg("assistant", "a1")]
    current = [
        _msg("user", "q1"), _msg("assistant", "a1"),
        _msg("user", "q2"),
    ]
    result = _merge_messages(prior, current)
    # q1/a1 should appear exactly once
    assert result.count(_msg("user", "q1")) == 1
    assert result[-1] == _msg("user", "q2")


def test_single_overlap_message():
    prior = [_msg("user", "only")]
    current = [_msg("user", "only"), _msg("assistant", "reply")]
    result = _merge_messages(prior, current)
    assert result == current  # prior fully consumed by overlap


def test_current_empty_returns_prior():
    """No current messages — no overlap found, prior is prepended to empty list."""
    prior = [_msg("user", "x")]
    assert _merge_messages(prior, []) == prior


def test_different_content_no_overlap():
    """Completely different histories — all of prior prepended."""
    prior = [_msg("user", "old1"), _msg("assistant", "old2")]
    current = [_msg("user", "new1")]
    result = _merge_messages(prior, current)
    assert len(result) == 3
    assert result[0] == _msg("user", "old1")
    assert result[-1] == _msg("user", "new1")
