"""Panel to trial settings and media lifecycle. Never open hardware or use remote models."""

import asyncio
from contextlib import contextmanager

import pytest

from desk import __main__ as cli
from desk import audition, dell, preferences
from desk.contracts import FRAME_BYTES, DeskError
from tools import piper_server


async def test_rendered_test_drains_and_does_not_open_capture(monkeypatch, capsys):
    events = []

    class Output:
        def __init__(self, *, gain):
            events.append(gain)

        async def __aenter__(self):
            events.append("open")
            return self

        async def __aexit__(self, *exc):
            events.append("closed")

        async def write(self, data):
            assert len(data) == FRAME_BYTES
            events.append(data[:1])

        async def drain(self):
            events.append("drained")

    def render(settings, sample):
        events.append((settings, sample))
        return b"x" * (FRAME_BYTES * 4 + 1)

    monkeypatch.setattr(audition, "DellSpeaker", Output)
    monkeypatch.setattr(audition, "render", render)
    monkeypatch.setattr(audition, "hardware", lambda: (True, "closed"))
    settings = preferences.Settings(3, "ryan", 105)
    await audition.output(settings, "count")
    assert events == [(settings, "count"), 0.03, "open", *([b"x"] * 5), "drained", "closed"]
    assert capsys.readouterr().out == "playing\n"


@pytest.mark.parametrize("status", [(False, "closed"), (True, "active"), (True, "unknown")])
async def test_hardware_busy_during_synthesis_fails_closed(monkeypatch, status):
    monkeypatch.setattr(audition, "render", lambda *a: bytes(FRAME_BYTES * 10))
    monkeypatch.setattr(audition, "hardware", lambda: status)
    monkeypatch.setattr(audition, "DellSpeaker", lambda **kw: pytest.fail("opened speaker"))
    with pytest.raises(DeskError):
        await audition.output(preferences.Settings(), "hello")


@pytest.mark.parametrize("mode", ["piper", "live", "wake-test"])
async def test_saved_settings_reach_piper_live_and_wake(monkeypatch, tmp_path, mode):
    piper = mode == "piper"
    settings = preferences.Settings(2, "alba", 92, chirp_volume=7)
    path = tmp_path / "audio.json"
    preferences.save(settings, path)
    monkeypatch.setattr(cli, "PREFS", path)
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", lambda *a: None)
    monkeypatch.setattr(cli, "default_model", lambda: tmp_path / "unused")
    monkeypatch.setattr(dell, "inspect_device", lambda: {"present": True, "accessible": True})
    events = []

    class TrialAudio:
        def __init__(self, *, gain, chirp_gain):
            events.append(("gain", gain, chirp_gain))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

    monkeypatch.setattr(dell, "DellAudio", TrialAudio)

    @contextmanager
    def fake_loopback(voice):
        events.append(("voice", voice))
        yield "http://127.0.0.1:12345/v1/audio/speech"

    monkeypatch.setattr(cli, "load_voice", lambda s: (s.voice, s.speed))
    monkeypatch.setattr(piper_server, "loopback", fake_loopback)

    async def prepare(action, cfg):
        if mode == "wake-test":
            assert action == "wake-test"
            return None
        assert action == "run"
        events.append(("provider", cfg["provider"]))
        return "unused"

    async def no_loop(audio, cfg, emit, **kwargs):
        return "stop"

    async def greeting(text, cfg, key):
        assert cfg["local_url"] == "http://127.0.0.1:12345/v1/audio/speech"
        return b"greeting"

    async def play(audio, sound):
        events.append(("played", sound))

    monkeypatch.setattr(cli, "prepare", prepare)
    monkeypatch.setattr(cli, "supervise", no_loop)
    monkeypatch.setattr("desk.chained._synthesize", greeting)
    monkeypatch.setattr("desk.chained._play", play)
    args = ["wake-test"] if mode == "wake-test" else ["run", "--piper"] if piper else ["run"]
    assert await cli.foreground(cli.parse(args)) == 0
    if piper:
        assert events == [
            ("voice", ("alba", 92)),
            ("provider", "local"),
            ("gain", 0.02, 0.07),
            ("played", b"greeting"),
        ]
    elif mode == "wake-test":
        assert events == [("gain", 0.02, 0.07)]
    else:
        assert events == [("provider", "gpt-live"), ("gain", 0.02, 0.07)]


async def test_muted_trial_never_opens_audio(monkeypatch):
    monkeypatch.setattr(dell, "inspect_device", lambda: pytest.fail("device probe"))
    with pytest.raises(DeskError, match="muted"):
        await cli.start(cli.parse(["run"]), settings=preferences.Settings(volume=0))
    for mode in ("run", "wake-test"):
        with pytest.raises(DeskError, match="muted"):
            await cli.start(cli.parse([mode]), settings=preferences.Settings(chirp_volume=0))


async def test_chirp_preview_is_the_actual_rising_cue_without_piper_or_capture(monkeypatch, capsys):
    from desk.sound import chirp_pcm

    events = []
    frames = []

    class SpeakerOnly:
        def __init__(self, *, gain):
            events.append(gain)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            events.append("closed")

        async def write(self, frame):
            frames.append(frame)

        async def drain(self):
            events.append("drain")

    monkeypatch.setattr(audition, "DellSpeaker", SpeakerOnly)
    monkeypatch.setattr(audition, "hardware", lambda: (True, "closed"))
    monkeypatch.setattr(audition, "render", lambda *a: pytest.fail("ran Piper"))
    await audition.output(preferences.Settings(volume=0, chirp_volume=8), "chirp")
    assert events == [0.08, "drain", "closed"]
    assert b"".join(frames) == chirp_pcm() and len(frames) == 7
    assert capsys.readouterr().out == "playing\n"
    with pytest.raises(ValueError):
        await audition.output(preferences.Settings(volume=4, chirp_volume=0), "chirp")
    monkeypatch.setattr(audition, "hardware", lambda: (True, "active"))
    with pytest.raises(DeskError):
        await audition.output(preferences.Settings(), "chirp")
    assert events == [0.08, "drain", "closed"]
