"""Unit tests for ChatEndpoint token and KV-cache usage telemetry."""

from __future__ import annotations

import io
import time
from unittest.mock import Mock

from eta0.run import ChatEndpoint, _endpoint_usage


def test_chat_endpoint_usage_metrics_aggregation_and_kv_hit_rate():
    ep = ChatEndpoint("http://127.0.0.1:8000/v1", "eta0-27b", "", time.monotonic() + 60)
    assert ep.usage_metrics() == {
        "usage_calls": 0,
        "prompt_tokens_total": 0,
        "mean_prompt_tokens": None,
        "max_prompt_tokens": None,
        "completion_tokens_total": 0,
        "cached_tokens_total": 0,
        "cached_usage_calls": 0,
        "kv_cache_hit_rate": None,
    }

    replies = iter(
        [
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok1"}}],
                "usage": {
                    "prompt_tokens": 4000,
                    "completion_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 2000},
                },
            },
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok2"}}],
                "usage": {
                    "prompt_tokens": 6000,
                    "completion_tokens": 80,
                    "prompt_tokens_details": {"cached_tokens": 5000},
                },
            },
        ]
    )
    ep.post = lambda url, payload: next(replies)
    ep.chat([{"role": "user", "content": "a"}])
    ep.chat([{"role": "user", "content": "b"}])
    assert ep.usage_metrics() == {
        "usage_calls": 2,
        "prompt_tokens_total": 10000,
        "mean_prompt_tokens": 5000.0,
        "max_prompt_tokens": 6000,
        "completion_tokens_total": 200,
        "cached_tokens_total": 7000,
        "cached_usage_calls": 2,
        "kv_cache_hit_rate": 0.7,
    }


def test_chat_endpoint_usage_handles_fallbacks_mixed_calls_and_invalid_values():
    ep = ChatEndpoint("http://127.0.0.1:8000/v1", "eta0-27b", "", time.monotonic() + 60)
    replies = iter(
        [
            # Call 1: no cached_tokens field at all (must not dilute hit-rate denominator)
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "1"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
            },
            # Call 2: invalid nested cached_tokens (False) falls back to valid top-level
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "2"}}],
                "usage": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 30,
                    "prompt_tokens_details": {"cached_tokens": False},
                    "cached_tokens": 1500,
                },
            },
            # Call 3: invalid prompt_tokens (bool) + cached_tokens > 0 must NOT inflate cache totals
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "3"}}],
                "usage": {
                    "prompt_tokens": True,
                    "completion_tokens": -5,
                    "prompt_tokens_details": {"cached_tokens": 999},
                },
            },
            # Call 4: cached_tokens exceeding prompt_tokens must be ignored
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "4"}}],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 600},
                },
            },
            # Call 5: nested zero is authoritative over conflicting top-level value
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "5"}}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "cached_tokens": 900,
                },
            },
            # Call 6: completion-only usage (no prompt_tokens)
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "6"}}],
                "usage": {"completion_tokens": 15, "cached_tokens": 50},
            },
            # Call 7: missing usage dict
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "7"}}],
            },
        ]
    )
    ep.post = lambda url, payload: next(replies)
    for _ in range(7):
        ep.chat([{"role": "user", "content": "x"}])

    m = ep.usage_metrics()
    assert m["usage_calls"] == 4
    assert m["prompt_tokens_total"] == 4500
    assert m["max_prompt_tokens"] == 2000
    assert m["completion_tokens_total"] == 80
    assert m["cached_usage_calls"] == 2
    assert m["cached_tokens_total"] == 1500
    # Matched prompt denominator for calls 2 & 5 is 2000 + 1000 = 3000 -> 1500/3000 = 0.5
    assert m["kv_cache_hit_rate"] == 0.5


def test_chat_endpoint_sse_stream_usage_recorded_once_for_cumulative_and_empty_choice_chunks():
    ep = ChatEndpoint(
        "http://127.0.0.1:8000/v1", "eta0-27b", "", time.monotonic() + 60, stream=True
    )
    sse = (
        b'data: {"id":"cmpl-1","model":"eta0-27b","choices":[{"delta":{"content":"hi"}}],'
        b'"usage":{"prompt_tokens":500,"completion_tokens":10,'
        b'"prompt_tokens_details":{"cached_tokens":400}}}\n\n'
        b'data: {"id":"cmpl-1","model":"eta0-27b","choices":[],'
        b'"usage":{"prompt_tokens":500,"completion_tokens":25,'
        b'"prompt_tokens_details":{"cached_tokens":400}}}\n\n'
        b"data: [DONE]\n\n"
    )
    ep.post = lambda url, payload: ep._consume_sse(io.BytesIO(sse))
    reply = ep.chat([{"role": "user", "content": "hi"}])
    assert reply["choices"][0]["message"]["content"] == "hi"
    m = ep.usage_metrics()
    assert m["usage_calls"] == 1
    assert m["prompt_tokens_total"] == 500
    assert m["completion_tokens_total"] == 25
    assert m["cached_tokens_total"] == 400
    assert m["kv_cache_hit_rate"] == 0.8


def test_endpoint_usage_helper_rejects_non_dict_and_unrestricted_mocks():
    assert _endpoint_usage(None) is None
    assert _endpoint_usage(object()) is None
    assert _endpoint_usage(Mock()) is None
    ep = ChatEndpoint("http://127.0.0.1:8000/v1", "eta0-27b", "", time.monotonic() + 60)
    assert isinstance(_endpoint_usage(ep), dict)


def test_result_json_has_consistent_lower_and_upper_usage_keys_in_legacy_mode(
    tmp_path, monkeypatch
):
    import json
    import sys
    from types import SimpleNamespace

    from test_harness import Robot, response

    import eta0.run as eta0_run

    class _DoneRobot(Robot):
        def __init__(self, *args, **kwargs):
            super().__init__(target=1)
            self.instruction = "touch the block"
            self.meta = {"initial_state_sha256": "abc"}
            self.completion = None

        def close(self):
            pass

    def fake_post(self, url, payload):
        r = response(oid="frame-0")
        r["usage"] = {
            "prompt_tokens": 1000,
            "completion_tokens": 40,
            "prompt_tokens_details": {"cached_tokens": 600},
        }
        return r

    monkeypatch.setitem(
        sys.modules,
        "eta0.rollout_libero_minimal",
        SimpleNamespace(ACTION_PROMPT="Use fake_step.", LiberoAdapter=_DoneRobot),
    )
    monkeypatch.setattr(eta0_run.ChatEndpoint, "count", lambda *a: 100)
    monkeypatch.setattr(eta0_run.ChatEndpoint, "post", fake_post)
    monkeypatch.delenv("ETA0_LIBERO_ROOT", raising=False)
    client = tmp_path / "client.json"
    client.write_text('{"base_url":"http://127.0.0.1:8000/v1","model":"27b","api_key":""}')
    out = tmp_path / "legacy_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eta0-run",
            "--mode",
            "base",
            "--task",
            "0",
            "--initial-index",
            "0",
            "--output",
            str(out),
            "--executor-client",
            str(client),
            "--instruction-mode",
            "original",
            "--no-completion-query",
            "--max-actions",
            "1",
        ],
    )
    eta0_run.main()
    result = json.loads((out / "rollout/RESULT.json").read_text())
    assert result["success"] is True
    assert "upper_usage" in result and result["upper_usage"] is None
    assert result["lower_usage"] == {
        "usage_calls": 1,
        "prompt_tokens_total": 1000,
        "mean_prompt_tokens": 1000.0,
        "max_prompt_tokens": 1000,
        "completion_tokens_total": 40,
        "cached_tokens_total": 600,
        "cached_usage_calls": 1,
        "kv_cache_hit_rate": 0.6,
    }
