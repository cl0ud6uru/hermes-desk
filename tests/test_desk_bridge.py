"""Owner-scoped replies and follow-up IPC, fully offline."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from desk import gateway_worker as bridge
from desk.brain import Brain
from desk.contracts import DeskError


def client(*events):
    result = SimpleNamespace(
        rpc=AsyncMock(
            side_effect=[
                {"session_id": "sid"},
                {"admission_id": "ok", "status": "queued", "ref": {"session_id": "sid"}},
                {},
            ]
        ),
        events=asyncio.Queue(),
    )
    for kind, answer, outcome in events:
        result.events.put_nowait(
            {
                "params": {
                    "session_id": "sid",
                    "admission_id": "ok",
                    "type": kind,
                    "payload": {"text": answer, "outcome": outcome},
                }
            }
        )
    return result


def redact(text, **kw):
    return text.replace("sensitive", "hidden")


@pytest.mark.parametrize("destination", ["phone", "chat"])
async def test_one_new_chat_confirmation_after_admission_and_one_matching_report(destination):
    api = client(("message.complete", "Only in the private chat", "completed"))
    sent = []

    async def notify(text, current, sid):
        assert sid == "sid"
        assert current is api and sent == [{"event": "admitted"}]
        assert "private" not in text and "living room" not in text
        sent.append("once")
        return True

    answer = await bridge.investigate(
        api,
        "Check why the living room is offline",
        destination,
        lambda **x: sent.append(x),
        redact,
        notify,
    )
    first, second = api.rpc.await_args_list
    assert first.args == ("session.create",)
    assert first.kwargs["cwd"] == str(Path(bridge.__file__).resolve().parents[1])
    assert second.args == ("prompt.submit",)
    assert "Check why the living room is offline" in second.kwargs["text"]
    assert "phone" not in second.kwargs["text"] and "voice_context" not in second.kwargs
    assert answer == "reported" and sent == [{"event": "admitted"}] + (
        ["once"] if destination == "phone" else []
    )


@pytest.mark.parametrize(
    "kind, outcome",
    [
        ("approval.request", ""),
        ("clarify.request", ""),
        ("session.replay_gap", ""),
        ("message.complete", "interrupted"),
    ],
)
async def test_no_completion_notice_for_control_cancel_or_failure(kind, outcome):
    api = client((kind, "partial", outcome))
    notify = AsyncMock()
    status = await bridge.investigate(api, "Find the fault", "phone", lambda **x: None, redact, notify)
    assert status == "incomplete"
    assert not notify.called
    if kind != "message.complete":
        assert api.rpc.await_args.args == ("prompt.cancel",)


async def test_uncertain_notify_is_never_repeated_or_sent_through_another_route():
    api = client(("message.complete", "sensitive", "completed"))
    notify = AsyncMock(side_effect=TimeoutError())
    status = await bridge.investigate(
        api, "Investigate the issue", "phone", lambda **x: None, redact, notify
    )
    notify.assert_awaited_once()
    assert "sensitive" not in notify.await_args.args[0]
    assert status == "unconfirmed" and api.rpc.await_count == 2


@pytest.mark.parametrize(
    "receipt",
    [
        {},
        {"admission_id": True},
        {"admission_id": " "},
        {"admission_id": "abc", "status": "rejected"},
        {"admission_id": "abc", "status": "unknown", "ref": {"session_id": "sid"}},
        {"admission_id": "abc", "status": "queued", "ref": {"session_id": "other"}},
        {"admission_id": "abc", "status": "started", "outcome": "failed", "ref": {"session_id": "sid"}},
        {"admission_id": "abc"},
    ],
)
async def test_no_promise_before_verifiable_receipt(receipt):
    api = client()
    api.rpc.side_effect = [{"session_id": "sid"}, receipt, {}]
    sent = Mock()
    async with asyncio.timeout(1):
        with pytest.raises((ValueError, KeyError)):
            await bridge.investigate(api, "Investigate the issue", "phone", sent, redact, AsyncMock())
    sent.assert_not_called()
    assert api.rpc.await_args.args == ("prompt.cancel",)


async def test_quick_lights_only_take_standalone_input_and_preserve_followup_context():
    api = client(("message.complete", "That is a smart bulb.", "completed"))
    quick = AsyncMock(side_effect=["The living room ceiling light is off.", None])
    track = bridge.VoiceBridge(api, Mock(), redact, quick)
    assert "is off" in await track.ask("Is the ceiling light on?")
    quick.assert_awaited_once_with("Is the ceiling light on?", api, "sid")
    api.rpc.assert_awaited_once()
    assert api.rpc.await_args.args == ("session.create",)
    assert "smart bulb" in await track.ask("What kind of bulb is that?")
    assert "living room ceiling light" in api.rpc.await_args.kwargs["voice_context"]
    api.events.put_nowait(
        {
            "params": {
                "session_id": "sid",
                "admission_id": "ok",
                "type": "message.complete",
                "payload": {"outcome": "completed", "text": "Done"},
            }
        }
    )
    api.rpc.side_effect = [{"admission_id": "ok"}]
    assert await track.ask("Turn on the ceiling light", "Question for context.") == "Done"
    assert api.rpc.await_args.kwargs["voice_context"] == "Question for context."
    assert quick.await_count == 2


async def test_uncertain_fast_action_never_resubmits_through_agent():
    api = client()
    quick = AsyncMock(side_effect=TimeoutError("private URL"))
    track = bridge.VoiceBridge(api, Mock(), redact, quick)
    assert "couldn't verify" in await track.ask("Turn on the ceiling light")
    quick.assert_awaited_once()
    api.rpc.assert_awaited_once()
    assert api.rpc.await_args.args == ("session.create",)


def fake_proc(*frames):
    reader = asyncio.StreamReader()
    for frame in frames:
        reader.feed_data(json.dumps(frame).encode() + b"\n")
    reader.feed_eof()
    return SimpleNamespace(stdout=reader, stdin=SimpleNamespace(write=Mock(), drain=AsyncMock()))


async def test_background_is_one_shot_and_does_not_leak_result_to_live():
    admitted = Mock()
    worker = Brain("python", full=True, destination="chat", admitted=admitted)
    proc = worker._proc = fake_proc({"event": "admitted"}, {"answer": "reported"})
    with pytest.raises(DeskError):
        await worker.ask("Investigate this", voice_context="old command")
    assert await worker.ask("Investigate this") == "reported"
    admitted.assert_called_once_with()
    assert json.loads(proc.stdin.write.call_args.args[0]) == {"text": "Investigate this"}
    with pytest.raises(DeskError):
        await worker.ask("Investigate this")
    proc.stdin.write.assert_called_once()


async def test_foreground_cannot_admit_background_work():
    with pytest.raises(DeskError):
        Brain("python", destination="chat", admitted=Mock())
    with pytest.raises(DeskError):
        Brain("python", full=True, destination="anywhere", admitted=Mock())
    with pytest.raises(ValueError):
        await Brain("python", full=True)._receive(fake_proc({"event": "admitted"}), "answer")
