"""Synthetic regressions for interruption, transport safety and local idle edges."""

import asyncio
import json
from contextlib import suppress
from unittest.mock import AsyncMock

import numpy as np
from aiortc.mediastreams import MediaStreamError

from desk.config import load_config
from desk.contracts import SAMPLES, SILENCE, DeskError
from desk.live import Call, Uplink


class Channel:
    def __init__(self):
        self.items = []

    def send(self, raw):
        event = json.loads(raw)
        self.items.append((event["delegation_item_id"], event["content"][0]["text"]))


def input_part(session, text, **fields):
    session.handle(json.dumps({"type": "input_transcript.added", "item": {"text": text}, **fields}))


def delegate(session, ident):
    session.handle(
        json.dumps(
            {
                "type": "delegation.created",
                "item": {"id": ident, "type": "delegation", "target": "client"},
            }
        )
    )


async def test_slow_first_answer_preserves_followup_ids_and_late_fragments():
    first = asyncio.Event()
    release = asyncio.Event()
    last = asyncio.Event()
    questions = []

    async def ask(text):
        questions.append(text)
        if len(questions) == 1:
            first.set()
            await release.wait()
        if len(questions) == 3:
            last.set()
        return "Answer to " + text

    session = Call(AsyncMock(), ask, load_config(), lambda _event: None)
    session.channel = Channel()
    session.accepting = True
    task = asyncio.create_task(session.turns())
    try:
        input_part(session, "Which planet?")
        delegate(session, "first")
        await asyncio.wait_for(first.wait(), 1)
        input_part(session, "How far")
        delegate(session, "second")
        input_part(session, " away?")
        input_part(session, "How large?")
        delegate(session, "third")
        delegate(session, "second")
        release.set()
        await asyncio.wait_for(last.wait(), 2)
        assert questions == ["Which planet?", "How far away?", "How large?"]
        assert session.channel.items == [
            (i, "Answer to " + t) for i, t in zip(("first", "second", "third"), questions, strict=True)
        ]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def test_speech_gap_seals_pending_unpunctuated_question_even_when_worker_busy():
    session = Call(AsyncMock(), None, load_config(), lambda x: None)
    session.accepting = True
    now = [100.0]
    session.clock = lambda: now[0]
    input_part(session, "first")
    delegate(session, "one")
    now[0] += 0.7
    input_part(session, "second")
    delegate(session, "two")
    now[0] += 4
    input_part(session, "next")
    assert [(t.ident, t.text) for t in [session.pending.get_nowait(), session.pending.get_nowait()]] == [
        ("one", "first"),
        ("two", "second"),
    ]
    assert session.text == "next"


async def test_hangup_with_queued_delegation_preempts_active_answer():
    session = Call(AsyncMock(), None, dict(load_config(), stop_phrases=["finish"]), lambda x: None)
    session.accepting = True
    session.busy = True
    input_part(session, "Go to sleep.")
    delegate(session, "halt")
    await asyncio.wait_for(session.watchdog(), 0.9)
    assert session.reason == "stop" and not session.accepting


async def test_natural_signoff_after_delegation_waits_for_continuation():
    ask = AsyncMock(return_value="Here's tomorrow's forecast.")
    session = Call(AsyncMock(), ask, dict(load_config(), full=True), lambda _: None)
    session.accepting = True
    session.channel = Channel()
    now = [100.0]
    session.clock = lambda: now[0]
    input_part(session, "I’m done.")
    delegate(session, "early")
    now[0] += 0.55
    input_part(session, " But what about tomorrow?")
    now[0] += 4
    input_part(session, "Okay, that’s all")
    delegate(session, "end")
    input_part(session, " I needed. Thanks!")
    now[0] += 2
    await asyncio.wait_for(session.turns(), 1)
    ask.assert_awaited_once_with("I’m done. But what about tomorrow?")
    assert session.reason == "stop" and not session.accepting


async def test_natural_signoff_requires_quiet_and_preempts_busy_worker():
    session = Call(AsyncMock(), None, load_config(), lambda _: None)
    session.accepting = session.busy = True
    now = [100.0]
    session.clock = lambda: now[0]
    input_part(session, "I'm done")
    now[0] += 1.0
    session.voice_at = now[0]  # more speech, but no transcript yet
    guard = asyncio.create_task(session.watchdog())
    try:
        await asyncio.sleep(0.08)
        assert session.accepting
        input_part(session, " cooking.")
        now[0] += 2
        await asyncio.sleep(0.08)
        assert session.accepting
        input_part(session, "That's all I needed.")
        now[0] += 1.2
        await asyncio.wait_for(guard, 0.6)
        assert session.reason == "stop" and not session.accepting
    finally:
        guard.cancel()
        await asyncio.gather(guard, return_exceptions=True)


async def test_media_loss_is_not_a_successful_hangup():
    session = Call(AsyncMock(), None, load_config(), lambda x: None)
    session.accepting = True
    track = AsyncMock()
    track.recv.side_effect = MediaStreamError
    await session.downlink(track)
    assert isinstance(session.failure, DeskError) and session.done.is_set() and not session.accepting


async def test_control_channel_loss_before_close_is_a_failure():
    session = Call(None, None, load_config(), lambda x: None)
    session.accepting = True
    session.disconnected()
    assert session.failure and not session.accepting
    normal = Call(None, None, load_config(), lambda x: None)
    normal.handle('{"type":"session.closed"}')
    normal.disconnected()
    assert not normal.failure and normal.reason == "closed"


async def test_speech_near_idle_deadline_has_bounded_grace_not_infinite_noise():
    mic = AsyncMock()
    mic.read.return_value = np.full(SAMPLES, 900, dtype="<i2").tobytes()
    session = Call(mic, None, load_config(), lambda x: None)
    session.accepting = True
    track = Uplink(session)
    now = [session.last + session.idle - 0.1]
    session.clock = lambda: now[0]
    for _i in range(4):
        await track.recv()
        now[0] += 0.021
    now[0] += 0.15
    assert not session.idle_expired(now[0])
    now[0] += 2.6
    await track.recv()
    assert session.idle_expired(now[0])
    track.stop()


async def test_silence_does_not_delay_shutdown():
    mic = AsyncMock()
    mic.read.return_value = SILENCE
    session = Call(mic, None, load_config(), lambda x: None)
    session.accepting = True
    track = Uplink(session)
    await track.recv()
    assert session.idle_expired(session.last + session.idle + 0.01)
    track.stop()


async def test_full_live_clarification_keeps_question_once_and_hangup_stays_local():
    ask = AsyncMock(return_value="It will rain.")
    session = Call(AsyncMock(), ask, dict(load_config(), full=True), lambda _: None)
    session.accepting = True
    session.channel = Channel()
    now = [100.0]
    session.clock = lambda: now[0]
    input_part(session, "What's the forecast")
    input_part(session, " for tomorrow?")
    session.output_at = 103.0  # Live asks which city itself; no Hermes turn yet.
    now[0] = 106.0
    input_part(session, "Louisville,")
    delegate(session, "location")
    input_part(session, " Kentucky.")  # final transcript fragment after delegation
    now[0] = 112.0
    input_part(session, "And Tuesday?")
    delegate(session, "next")
    now[0] = 118.0
    input_part(session, "Go to sleep.")
    delegate(session, "hangup")
    now[0] += 2
    await asyncio.wait_for(session.turns(), 1)
    first, second = ask.await_args_list
    assert first.args == ("Louisville, Kentucky.",)
    assert "What's the forecast for tomorrow?" in first.kwargs.get("voice_context", "")
    assert second.args == ("And Tuesday?",) and not second.kwargs.get("voice_context")
    assert session.channel.items == [("location", "It will rain."), ("next", "It will rain.")]
    assert session.reason == "stop"


async def test_unclaimed_speech_does_not_become_an_old_instruction():
    for full, prior, gap in (
        (True, "What's the forecast?", 31),
        (True, "Turn the fan on.", 5),
        (False, "What's the forecast?", 5),
    ):
        ask = AsyncMock(return_value="Answer")
        session = Call(AsyncMock(), ask, dict(load_config(), full=full), lambda _: None)
        session.accepting = True
        session.channel = Channel()
        now = [100.0]
        session.clock = lambda now=now: now[0]
        input_part(session, prior)
        session.output_at = 103.0
        now[0] += gap
        input_part(session, "Louisville.")
        delegate(session, "current")
        now[0] += 3
        input_part(session, "Go to sleep.")
        delegate(session, "hangup")
        now[0] += 2
        await asyncio.wait_for(session.turns(), 1)
        ask.assert_awaited_once_with("Louisville.")
