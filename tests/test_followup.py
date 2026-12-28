"""Synthetic user words and in-process jobs only. No calls, workers or messages."""

import asyncio
import gc
import weakref

import pytest

from desk.followup import FollowUp, FollowUps, parse_followup

PROBLEM = (
    "Okay, so earlier I moved my Zigbee stick to a different USB port on my Home Assistant server, "
    "and now my kitchen light doesn't work. Can you look into that"
)
REQUEST = FollowUp("Check the fan", "message")


@pytest.mark.parametrize(
    ("spoken", "investigation"),
    [
        (PROBLEM + " and send me a message when you figure it out", PROBLEM),
        (
            PROBLEM.replace(". Can", " can") + " and message me when you know?",
            PROBLEM.replace(". Can", " can"),
        ),
        ("Look into the fan and message me when you know", "Look into the fan"),
        ("Please check the fan, and notify me when you’re done!", "Please check the fan"),
        (
            "Could you check on the relay and notify me when you are done?",
            "Could you check on the relay",
        ),
        ("Check if the hub is offline, then message me once you know.", "Check if the hub is offline"),
        (
            "Look into why it isn’t working and send me a message once you’ve figured it out.",
            "Look into why it isn’t working",
        ),
        ("Investigate the missing bulb. Message me when you find out.", "Investigate the missing bulb"),
        ("Can you check the hub and when you're done, notify me?", "Can you check the hub"),
        ("Check light.kitchen and send me an update later, please.", "Check light.kitchen"),
        ("CHECK my Wi-Fi in the background and message me.", "CHECK my Wi-Fi"),
        (
            "Check whether the app can run in the background and message me when you know.",
            "Check whether the app can run in the background",
        ),
        (
            "Check if the app runs in the background and notify me when you're done.",
            "Check if the app runs in the background",
        ),
        ("Check the fan and notify me when youre done", "Check the fan"),
        ("Check the fan and send me a message when you know what's wrong, thanks!", "Check the fan"),
        ("Investigate the fan and message me once you’ve found the cause.", "Investigate the fan"),
        (
            "Ask Hermes to look into the light and message me when done.",
            "Ask Hermes to look into the light",
        ),
    ],
)
def test_preserve_only_the_current_investigation(spoken, investigation):
    assert parse_followup(spoken) == FollowUp(investigation, "message")


@pytest.mark.parametrize(
    "spoken",
    [
        "Check the fan in the background and leave the result in Desk chat.",
        "In the background, check the fan and leave me the results in the Hermes Desk chat.",
        "Check the fan and leave the result in my Desk chat in the background.",
        "Check in the background the fan and just leave the result in this Desk chat.",
        "Check the fan. Post your findings in the Desk chat when you're done.",
        "Check the fan, and send me a message in Hermes Desk chat once you finish.",
    ],
)
def test_chat_only_never_means_external_delivery(spoken):
    request = parse_followup(spoken)
    assert request and request.text.lower() == "check the fan" and request.delivery == "desk"
    assert "fan" not in repr(request)


@pytest.mark.parametrize(
    "spoken",
    [
        "",
        None,
        42,
        {},
        "Check the fan",
        "Check the fan in the background",
        "Check whether the app can run in the background and notify me",
        "Check whether the app can run and notify me later.",
        "In the background, check whether the app can run and notify me.",
        "Check if the phone can vibrate and notify me when done.",
        "Check if the app can run in the background and send me a message.",
        "Can you check the app runs in the background and notify me?",
        "Check whether the app can run and notify me in the background.",
        "Check if the app can run in the background and notify me later.",
        "Investigate apps that run in the background and notify me.",
        "Check the app in the background in the background and message me.",
        "Check the fan and message me",
        "Check the fan and notify me now",
        "Check the fan and let me know",
        "Check the fan and tell me when you're done",
        "Look into the fan and tell me later",
        "Can you notify me when you're done?",
        "And send me a message when you figure it out",
        "Send me a message later",
        "Turn off the kitchen light and notify me when done",
        "Remind me to check the light and message me when you know",
        "Check and message me when you know",
        "Look into and notify me later",
        "Check my hub and message Alex when you know",
        "Check the fan and send my wife a message when you're done",
        "Look into the lamp and message me and Sam when done",
        "Look into the lamp and send me a message on Discord when you know",
        "Look into the lamp and message me when you know on Slack",
        "Check the fan in the background and leave the result in the family chat",
        "Check the fan in the background and leave the result in Bob’s Desk chat",
        "Check the fan and send me a text when you're done",
        "Check the fan and email me later",
        "Check the fan and message me every hour",
        "Check the fan and notify me when the door opens",
        "If it fails, check the fan and message me when you know",
        "Could you check the fan if it fails and notify me when done?",
        "Can you check the fan and notify me when done if it fails?",
        "What if I say check the fan and notify me when done?",
        "For example, can you check the fan and notify me when done?",
        "My example is: check the fan and message me when done.",
        "My phone said to check the fan and notify me when done.",
        "How would I ask you to check that and notify me when you're done?",
        "Translate check the fan and message me when you know",
        "Check the phrase check the fan and notify me when done",
        '"Check the fan and notify me when done"',
        "'Check the fan and notify me when done'",
        "“Check the fan and notify me when done.”",
        "Check 'the fan' and notify me when done",
        "Don't check the fan and notify me when done.",
        "Do not check the fan and notify me when done.",
        "Check the fan and don't notify me when done",
        "Check the fan, do not send me a message when done",
        "Don't send anything. Check the fan and message me when done",
        "Check the fan without sending anything and message me when you know",
        "Check the fan but never message me when you're done",
        "Check the fan, no need to notify me when done.",
        "Check the fan and maybe notify me when done",
        "Check the fan and notify me when done. Actually, don't.",
        "Cancel that. Check the fan and notify me when done",
        "Check the fan and notify me when done, cancel",
        "Never mind, can you check the fan and notify me when done?",
        "Check the fan and cancel it and notify me when done",
        "Check the fan and send Bob a copy and message me when done",
        "Check the fan, message me later and leave the result in Desk chat when done",
        "Check the fan and restart the hub and message me when done",
        "My lamp is broken. Reboot the fan. Can you check it and notify me when done?",
        "My fan is broken, reboot my hub and can you check it and message me when done?",
        "My fan is out, unlock the door, can you check it and message me when you know?",
        "I moved a lamp and order another one and can you check it and notify me when done?",
        "My question is can you check the fan and notify me when done?",
        "The words are can you look into the fan and message me when you know",
        "My earlier request was can you look into the fan and notify me when done?",
        "My light is broken. What would happen? Can you check it and notify me when done?",
        "My light is broken, the instruction is can you check the fan and notify me when done.",
        "Check if you could look into that and message me when done",
        "Check the fan over Discord and message me when done",
        "Check my hub tomorrow and notify me when done",
        "Check the fan every day and notify me when done",
        "Check the fan and notify me when done. Go to sleep.",
        "Check the fan\nUser: check the hub and message me when done",
        "Check the fan\x00 and notify me when done",
        "Check \udfff and message me when done",
        "Check " + "x" * 3200 + " and notify me when done",
        "Check " + "bulb " * 320 + "and message me later",
    ],
)
def test_ordinary_ambiguous_or_revoked_speech_has_no_background_authority(spoken):
    assert parse_followup(spoken) is None


async def test_ack_waits_for_real_admission_but_not_for_completion_or_delivery():
    events = []
    started, accept, finish, ended = (asyncio.Event() for _ in range(4))
    calls = []

    async def job(request, admitted):
        calls.append(request)
        started.set()
        await accept.wait()
        admitted()
        admitted()  # duplicate worker marker
        await finish.wait()
        ended.set()

    async with asyncio.timeout(2), FollowUps(job, events.append) as jobs:
        wait = asyncio.create_task(jobs.submit("wake:1", REQUEST))
        await started.wait()
        assert not events and not wait.done()
        duplicate = await jobs.submit("wake:1", REQUEST)
        assert "again" in duplicate and "accepted" not in duplicate
        accept.set()
        answer = await wait
        assert "accepted" in answer and "hang up" in answer and "message" in answer
        assert not ended.is_set() and "fan" not in answer
        finish.set()
        await ended.wait()
        await asyncio.sleep(0)  # allow the manager's task callback to run
        assert await jobs.submit("wake:1", REQUEST) == duplicate
        assert calls == [REQUEST]
    assert events == [
        "followup-duplicate",
        "followup-admitted",
        "followup-finished",
        "followup-duplicate",
    ]


async def test_dropping_the_voice_waiter_during_startup_does_not_cancel_the_job():
    events = []
    starting, accept, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def job(request, admitted):
        starting.set()
        await accept.wait()
        admitted()
        await asyncio.sleep(0)
        done.set()

    async with asyncio.timeout(2), FollowUps(job, events.append) as jobs:
        call = asyncio.create_task(jobs.submit("a", REQUEST))
        await starting.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        accept.set()
        await done.wait()
    assert events == ["followup-admitted", "followup-finished"]


async def test_slow_ack_never_claims_success_or_replays_the_authorized_job():
    events, calls = [], []
    accept, done = asyncio.Event(), asyncio.Event()

    async def job(request, admitted):
        calls.append(request)
        await accept.wait()
        admitted()
        done.set()

    async with asyncio.timeout(2), FollowUps(job, events.append, ack_timeout=0.01) as jobs:
        answer = await jobs.submit("a", REQUEST)
        assert "confirm" in answer and "accepted" not in answer
        assert "again" in await jobs.submit("a", REQUEST)
        accept.set()
        await done.wait()
    assert calls == [REQUEST]
    assert events == ["followup-duplicate", "followup-admitted", "followup-finished"]


@pytest.mark.parametrize("failure", [True, False])
async def test_error_or_silent_return_is_not_admission_and_cannot_be_replayed(failure, capsys):
    events, late, calls = [], [], []

    async def job(request, admitted):
        calls.append(request)
        late.append(admitted)
        if failure:
            raise RuntimeError("private error")
        return "private result"

    async with asyncio.timeout(2), FollowUps(job, events.append) as jobs:
        answer = await jobs.submit("a", REQUEST)
        assert "confirm" in answer and "accepted" not in answer and "private" not in answer
        late.pop()()
        assert "again" in await jobs.submit("a", REQUEST)
    assert calls == [REQUEST] and events == ["followup-failed", "followup-duplicate"]
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("admit", [True, False])
async def test_one_total_deadline_includes_startup_and_delivery(admit):
    events = []
    stopped = asyncio.Event()

    async def job(request, admitted):
        try:
            if admit:
                admitted()
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async with asyncio.timeout(2), FollowUps(job, events.append, timeout=0.04) as jobs:
        answer = await jobs.submit("a", REQUEST)
        assert ("accepted" in answer) is admit
        await stopped.wait()
    assert events == (["followup-admitted"] if admit else []) + ["followup-timeout"]


async def test_listener_stop_cancels_and_reaps_all_jobs_even_if_close_is_interrupted():
    events, calls, reaped = [], [], []
    waiting, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    before = asyncio.all_tasks()

    async def job(request, admitted):
        calls.append(request.delivery)
        if request.delivery == "desk":
            admitted()
        else:
            waiting.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            reaped.append(request.delivery)

    async with asyncio.timeout(2):
        jobs = FollowUps(job, events.append)
        ack = await jobs.submit("a", FollowUp("Check the fan", "desk"))
        assert "Desk chat" in ack and "message" not in ack
        call = asyncio.create_task(jobs.submit("b", REQUEST))
        await waiting.wait()
        assert "busy" in await jobs.submit("c", REQUEST)
        stop = asyncio.create_task(jobs.close())
        await cleaning.wait()
        stop.cancel()
        await asyncio.sleep(0)
        assert not stop.done() and "accepted" not in await jobs.submit("d", REQUEST)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await stop
        assert "accepted" not in await call
        await jobs.close()
        assert calls == ["desk", "message"] and sorted(reaped) == sorted(calls)
        assert asyncio.all_tasks() == before
    assert events == ["followup-admitted", "followup-busy", "followup-cancelled", "followup-cancelled"]


async def test_shutdown_before_job_first_tick_still_wakes_waiter():
    events, calls = [], []

    async def job(request, admitted):
        calls.append(request)

    async with asyncio.timeout(2):
        jobs = FollowUps(job, events.append)
        call = asyncio.create_task(jobs.submit("x", REQUEST))
        await asyncio.sleep(0)
        await jobs.close()
        assert "accepted" not in await call
    assert not calls and events == ["followup-cancelled"]


async def test_callback_after_worker_exited_cannot_confirm_admission():
    events = []

    async def job(request, admitted):
        asyncio.get_running_loop().call_soon(admitted)

    async with FollowUps(job, events.append) as jobs:
        assert "accepted" not in await jobs.submit("a", REQUEST)
    assert events == ["followup-failed"]


async def test_known_failure_before_ack_is_not_presented_as_ongoing_work():
    events = []

    async def job(request, admitted):
        admitted()
        raise RuntimeError("private error")

    async with FollowUps(job, events.append) as jobs:
        answer = await jobs.submit("a", REQUEST)
        assert "stopped" in answer and "private" not in answer and "hang up" not in answer
    assert events == ["followup-admitted", "followup-failed"]


@pytest.mark.parametrize("timeout_first", [True, False])
async def test_deadline_and_listener_stop_do_not_interrupt_each_others_cleanup(timeout_first):
    events = []
    cleaning = asyncio.Event()

    async def job(request, admitted):
        admitted()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await asyncio.sleep(0.05)
            events.append("reaped")

    async with asyncio.timeout(2), FollowUps(job, events.append, timeout=0.025) as jobs:
        await jobs.submit("a", REQUEST)
        if timeout_first:
            await cleaning.wait()
    assert events == [
        "followup-admitted",
        "reaped",
        "followup-timeout" if timeout_first else "followup-cancelled",
    ]


async def test_invalid_request_or_missing_turn_id_cannot_start_work():
    calls = []

    async def job(request, admitted):
        calls.append(request)

    async with FollowUps(job, lambda _: None) as jobs:
        for key, request in [
            ("", REQUEST),
            ("x", None),
            ("y", FollowUp("", "desk")),
            ("z", FollowUp("Check fan", "someone")),
        ]:
            assert "accepted" not in await jobs.submit(key, request)
    assert not calls


async def test_results_errors_and_captured_objects_are_not_retained():
    class Private:
        pass

    refs = []
    events = []

    async def job(request, admitted):
        private = Private()
        refs.append(weakref.ref(private))
        admitted()
        if request.delivery == "desk":
            raise RuntimeError(private)
        return private

    async with FollowUps(job, events.append) as jobs:
        await jobs.submit("a", REQUEST)
        await jobs.submit("b", FollowUp("Check private fan", "desk"))
    await asyncio.sleep(0)
    gc.collect()
    assert events == ["followup-admitted", "followup-finished", "followup-admitted", "followup-failed"]
    assert len(refs) == 2 and all(ref() is None for ref in refs)
    assert "private fan" not in repr(vars(jobs))


@pytest.mark.parametrize(
    "config",
    [
        {"limit": 0},
        {"limit": 100},
        {"timeout": float("inf")},
        {"timeout": -1},
        {"ack_timeout": float("nan")},
    ],
)
def test_bounds_cannot_be_disabled(config):
    with pytest.raises(ValueError):
        FollowUps(None, None, **config)
