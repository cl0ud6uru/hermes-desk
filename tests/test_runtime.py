import asyncio
from pathlib import Path

import pytest

from desk.config import load_config
from desk.contracts import SILENCE, DeskError
from desk.runtime import supervise


def test_normal_config():
    cfg = load_config()
    assert cfg["provider"] == "gpt-live"
    assert cfg["idle_seconds"] == 30
    assert cfg["call_seconds"] <= 180
    assert "go to sleep" in cfg["stop_phrases"]


@pytest.mark.parametrize(
    "bad",
    [
        "idle_seconds=0",
        "idle_seconds=true",
        'provider="auto"',
        "gain=nan",
        "threshold=0.01",
        'audio_device="default"',
        "stop_phrases=[]",
        "call_seconds=999",
        "foo=1",
        "bad file",
    ],
)
def test_fail_closed_config(bad, tmp_path):
    filename = Path(tmp_path, "test.toml")
    filename.write_text(bad)
    with pytest.raises(DeskError):
        load_config(filename)


class Sound:
    def __init__(self):
        self.in_count = self.out_count = self.drops = self.flushes = self.drains = 0

    async def read(self):
        await asyncio.sleep(0.001)
        self.in_count += 1
        return SILENCE

    async def write(self, frame, *, chirp=False):
        assert chirp  # this supervisor emits only local tones
        assert len(frame) == len(SILENCE)
        self.out_count += 1

    async def drain(self):
        self.drains += 1

    async def discard_input(self):
        self.drops += 1

    async def flush(self):
        self.flushes += 1


class Trigger:
    def __enter__(self):
        self.n = 0
        return self

    def __exit__(self, *a):
        pass

    def feed(self, frame):
        self.n += 1
        return self.n == 5


async def test_local_test_has_no_cloud_or_brain():
    sound, events = Sound(), []
    assert (
        await supervise(
            sound, load_config(), events.append, gate=Trigger, call=None, seconds=1, once=True
        )
        == "wake"
    )
    assert sound.in_count == 5 and sound.out_count and sound.drains
    assert "wake" in events and "connecting" not in events


async def test_nothing_sent_before_wake_and_off_after_hangup():
    sound, events = Sound(), []

    async def call():
        assert sound.in_count == 5 and sound.drops >= 2
        assert events[-1] == "connecting"
        return "stop"

    result = await supervise(
        sound, load_config(), events.append, gate=Trigger, call=call, seconds=1, once=True
    )
    assert result == "stop" and sound.drops >= 3
    assert events == ["armed", "wake", "connecting", "stop", "off"]


async def test_deadline_cancels_pending_work():
    sound, events = Sound(), []
    cancelled = asyncio.Event()

    async def call():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    result = await supervise(
        sound, load_config(), events.append, gate=Trigger, call=call, seconds=0.15, once=False
    )
    assert result == "limit" and cancelled.is_set() and sound.flushes and events[-1] == "off"
    assert sound.drains == 1 and sound.out_count == 7


async def test_standby_expiry_does_not_chirp():
    class NoWake(Trigger):
        def feed(self, frame):
            return False

    sound = Sound()
    assert (
        await supervise(
            sound, load_config(), lambda event: None, gate=NoWake, call=None, seconds=0.025, once=True
        )
        == "limit"
    )
    assert sound.drains == 0 and not sound.out_count


async def test_failure_never_reconnects_or_uses_fallback():
    sound, events = Sound(), []

    async def call():
        raise DeskError("provider unavailable")

    with pytest.raises(DeskError):
        await supervise(
            sound, load_config(), events.append, gate=Trigger, call=call, seconds=1, once=False
        )
    assert events.count("connecting") == 1 and events[-1] == "off" and sound.flushes


async def test_standby_hangs_up_releases_speaker_and_rearms():
    sound, events = Sound(), []
    armed_again = asyncio.Event()

    def status(event):
        events.append(event)
        if event == "armed" and events.count("armed") == 2:
            armed_again.set()

    async def call():
        return "stop"

    def release():
        assert sound.drains == 1
        events.append("released")

    task = asyncio.create_task(
        supervise(
            sound,
            load_config(),
            status,
            gate=Trigger,
            call=call,
            seconds=None,
            once=False,
            after_call=release,
        )
    )
    try:
        await asyncio.wait_for(armed_again.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert events == ["armed", "wake", "connecting", "released", "stop", "armed", "off"]
