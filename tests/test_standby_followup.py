"""No real audio, model, device or notification. Exercise listener vs. foreground lifetimes."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from desk import __main__ as cli
from desk import brain, followup

MESSAGE = "Check why the kitchen light is offline and message me when you know."
CHAT = "Check the fan in the background and leave the result in the Hermes Desk chat."
REF = "Can you look into that and send me a message when you figure it out?"


@pytest.mark.parametrize(("text", "route"), [(MESSAGE, "phone"), (CHAT, "chat")])
async def test_voice_ends_before_one_followup_finishes(monkeypatch, text, route):
    events, workers, prompts = [], [], []
    release, ended = asyncio.Event(), asyncio.Event()

    class Worker:
        def __init__(self, python, *, full, destination=None, admitted=None, report=None):
            assert python == "interpreter" and full
            self.destination, self.admit = destination, admitted
            workers.append(destination)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            events.append(("closed", self.destination))

        async def ask(self, task):
            assert self.destination == route
            prompts.append(task)
            self.admit()
            await release.wait()
            return "reported"

    async def live(audio, ask, cfg, emit, exchange):
        reply = await ask(text, voice_context="not permission; do not forward")
        assert "accepted" in reply and "hang up" in reply
        assert "again" in await ask(text.lower().rstrip("."))
        return "stop"

    def record(event):
        events.append(event)
        if event == "followup-finished":
            ended.set()

    monkeypatch.setattr(cli, "preload_live", lambda: (Worker, live, None))
    monkeypatch.setattr(brain, "Brain", Worker)
    cfg = {"provider": "gpt-live", "full": True}
    async with asyncio.timeout(2), cli.listener_followups("interpreter", record) as jobs:
        assert await cli.conversation(None, cfg, "interpreter", record, followups=jobs) == "stop"
        assert workers == [None, route]
        assert prompts == [followup.parse_followup(text).text]
        assert events == ["followup-admitted", "followup-duplicate", ("closed", None)]
        release.set()
        await ended.wait()
    assert events[3:] == [("closed", route), "followup-finished"]


@pytest.mark.parametrize("status", ["incomplete", "unconfirmed", "nonsense"])
async def test_unconfirmed_notice_is_not_finished_or_retried(monkeypatch, status):
    events = []
    stopped = asyncio.Event()
    submitted = []

    def record(event):
        events.append(event)
        if event == "followup-failed":
            stopped.set()

    def worker(python, *, full, destination, admitted):
        assert full and destination == "phone"
        submitted.append(destination)
        client = AsyncMock()

        async def ask(task):
            admitted()
            return status

        client.__aenter__.return_value.ask = ask
        return client

    monkeypatch.setattr(brain, "Brain", worker)
    async with asyncio.timeout(2), cli.listener_followups("interpreter", record) as jobs:
        ask = followup.route_followups(AsyncMock(), jobs)
        await ask(MESSAGE)
        await stopped.wait()
    assert submitted == ["phone"] and events == ["followup-admitted", "followup-failed"]


@pytest.mark.parametrize(
    "request_text",
    [
        "Check the fan and notify me when done.",
        "Turn off the ceiling light!",
        "Can you turn on the ceiling light?",
    ],
)
@pytest.mark.parametrize("overlap", ["immediate", "second-handoff", "late-start"])
async def test_quick_correction_survives_punctuation_and_repeated_handoff(request_text, overlap):
    from desk.config import load_config
    from desk.fast_home import _parse
    from desk.live import Call

    normal = AsyncMock(return_value="Understood.")
    jobs = AsyncMock()
    jobs.submit.return_value = "Unexpected background job."
    ask = followup.route_followups(normal, jobs)
    session = Call(AsyncMock(), ask, dict(load_config(), full=True), lambda _: None)
    session.channel = Mock()
    session.accepting = True
    clock = [100.0]
    session.clock = lambda: clock[0]

    def words(text):
        session.handle(json.dumps({"type": "input_transcript.added", "item": {"text": text}}))

    def delegate(ident):
        item = {"type": "delegation", "target": "client", "id": ident}
        session.handle(json.dumps({"type": "delegation.created", "item": item}))

    assert followup.parse_followup(request_text) or _parse(request_text)
    if overlap == "late-start":
        delegate("one")
        clock[0] += 1.35
        words(request_text)
    else:
        words(request_text)
        delegate("one")
    if overlap == "second-handoff":
        clock[0] += 0.03
        delegate("two")
    clock[0] += 0.1
    correction = " Actually, don't."
    async with asyncio.TaskGroup() as tasks:
        consumer = tasks.create_task(session.turns())
        await asyncio.sleep(0)  # Give the queue a chance to dispatch a premature turn.
        jobs.submit.assert_not_called()
        normal.assert_not_called()
        words(correction)
        clock[0] += 2
        words("Go to sleep.")
        delegate("stop")
        clock[0] += 2
        await asyncio.wait_for(consumer, 1)
    jobs.submit.assert_not_called()
    normal.assert_awaited_once_with(request_text + correction)
    assert _parse(normal.await_args.args[0]) is None
    session.channel.send.assert_called_once()
    assert json.loads(session.channel.send.call_args.args[0])["delegation_item_id"] == "one"
    assert session.reason == "stop"


async def test_embedded_capability_question_stays_foreground_verbatim():
    normal = AsyncMock(return_value="ordinary")
    jobs = AsyncMock()
    ask = followup.route_followups(normal, jobs)
    question = "Check whether the app can run in the background and notify me."
    assert await ask(question) == "ordinary"
    normal.assert_awaited_once_with(question)
    jobs.submit.assert_not_called()


async def test_current_transcript_only_no_history_as_commands_or_authorization():
    normal = AsyncMock(return_value="ordinary")
    jobs = AsyncMock()
    ask = followup.route_followups(normal, jobs)
    assert await ask("What time is it?", voice_context=MESSAGE) == "ordinary"
    normal.assert_awaited_once_with("What time is it?", voice_context=MESSAGE)
    assert "what" in (await ask(REF)).lower()
    jobs.submit.assert_not_called()
    await ask("Turn off the kitchen light")
    await ask(REF)
    task = jobs.submit.await_args.args[1]
    assert task.delivery == "message" and "kitchen light" in task.text
    assert "turn off" not in task.text.lower()
    assert "what" in (await followup.route_followups(normal, jobs)(REF)).lower()
    await ask("Compare the kitchen light and ceiling light")
    assert "what" in (await ask(REF)).lower()
    jobs.submit.assert_awaited_once()


async def test_context_within_request_is_not_overwritten_by_prior_subject():
    jobs = AsyncMock()
    ask = followup.route_followups(AsyncMock(), jobs)
    await ask("Is my bedroom light on?")
    problem = "I moved my Zigbee stick and now my kitchen light doesn't work. " + REF
    await ask(problem)
    submitted = jobs.submit.await_args.args[1]
    assert "Zigbee" in submitted.text and "kitchen light" in submitted.text
    assert "bedroom" not in submitted.text


@pytest.mark.parametrize("full", [True, False])
async def test_one_call_never_detaches_work(monkeypatch, full):
    client = AsyncMock()
    client.__aenter__.return_value.ask.return_value = "ordinary"

    async def live(audio, ask, cfg, emit, exchange):
        return await ask(MESSAGE)

    monkeypatch.setattr(cli, "preload_live", lambda: (lambda *a, **k: client, live, None))
    cfg = {"provider": "gpt-live", "full": full}
    assert await cli.conversation(None, cfg, "interpreter") == "ordinary"
    client.__aenter__.return_value.ask.assert_awaited_once_with(MESSAGE)
