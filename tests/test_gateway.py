"""No sound devices, gateway or provider needed."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from desk.__main__ import parse
from desk.gateway_worker import NEEDS_INPUT, ON_SCREEN, speakable, turn
from desk.live_worker import FULL_PERSONA, PERSONA


def test_full_is_a_single_explicit_live_trial():
    assert not parse(["run"]).full
    assert parse(["run", "--full"]).seconds == 90
    assert parse(["run", "--full", "--seconds", "180"]).full
    for args in (
        ["wake-test"],
        ["doctor"],
        ["run", "--repeat"],
        ["run", "--piper"],
        ["run", "--seconds", "181"],
        ["run", "--config", "other.toml"],
    ):
        with pytest.raises(SystemExit):
            parse([*args, "--full"])
    assert "No tools" in PERSONA and "No tools" not in FULL_PERSONA


def gateway():
    return SimpleNamespace(events=asyncio.Queue(), rpc=AsyncMock(return_value={"admission_id": "own"}))


def event(kind, sid="call", owner="own", **payload):
    return {"params": {"session_id": sid, "admission_id": owner, "type": kind, "payload": payload}}


async def test_only_the_matching_final_and_fixed_tool_marker_are_forwarded():
    client, sent = gateway(), []
    for frame in (
        event("message.complete", sid="other", outcome="completed", text="private"),
        event("message.complete", owner="other", outcome="completed", text="private"),
        event("tool.complete", tool_name="web_search", result="private"),
        event("message.delta", text="partial"),
        event("message.complete", outcome="completed", text="sunny"),
    ):
        client.events.put_nowait(frame)
    answer = await turn(client, "call", "weather?", lambda **x: sent.append(x), lambda t, **kw: t)
    assert answer == "sunny" and sent == [{"event": "tool-web"}]
    assert client.rpc.await_count == 1
    assert client.rpc.await_args.kwargs["surface"] == "voice-live"
    assert "toolsets" not in client.rpc.await_args.kwargs


@pytest.mark.parametrize("kind", ["approval.request", "clarify.request"])
async def test_never_approve_and_cancel_just_our_input(kind):
    client = gateway()
    client.events.put_nowait(event(kind, owner=None, text="private"))
    answered = await turn(client, "call", "yes", lambda **kw: None, None)
    assert answered == NEEDS_INPUT
    submit, cancel = client.rpc.await_args_list
    assert submit.args == ("prompt.submit",) and cancel.args == ("prompt.cancel",)
    assert submit.kwargs["input_id"] == cancel.kwargs["input_id"]
    assert cancel.kwargs["session_id"] == "call"


async def test_ambiguous_submit_does_not_retry():
    client = gateway()
    client.rpc.side_effect = [TimeoutError(), {}]
    with pytest.raises(TimeoutError):
        await turn(client, "call", "question", None, None)
    submit, cancel = client.rpc.await_args_list
    assert cancel.args == ("prompt.cancel",)
    assert submit.kwargs["input_id"] == cancel.kwargs["input_id"]


def test_sensitive_final_is_not_spoken():
    assert speakable("private", lambda t, **kw: "redacted") == ON_SCREEN
    assert speakable("https://example.org/secret", lambda t, **kw: t) == ON_SCREEN


async def test_recent_exchange_uses_native_voice_context_not_current_command():
    client = gateway()
    client.events.put_nowait(event("message.complete", outcome="completed", text="Rain tomorrow."))
    context = "User: What's the forecast for tomorrow?"
    result = await turn(client, "call", "Louisville.", None, lambda t, **kw: t, voice_context=context)
    assert result == "Rain tomorrow."
    sent = client.rpc.await_args.kwargs
    assert sent["text"] == "Louisville." and sent["voice_context"] == context
