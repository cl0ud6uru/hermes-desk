"""Contracts at the boundaries between the three adapters and the foreground CLI."""

import asyncio
from pathlib import Path

import pytest

from desk import __main__ as cli
from desk import runtime
from desk.config import load_config
from desk.contracts import DeskError


class Worker:
    def __init__(self):
        self.proceed = asyncio.Event()
        self.starting = asyncio.Event()
        self.disposed = False
        self.closed = False

    async def __aenter__(self):
        try:
            self.starting.set()
            await self.proceed.wait()
            return self
        finally:
            self.disposed = True

    async def __aexit__(self, *exc):
        self.closed = True

    async def ask(self, text):
        assert self.proceed.is_set() and not self.closed
        return text[::-1]


async def test_hermes_warmup_overlaps_link_but_must_finish_before_text():
    worker = Worker()

    async def session(ask):
        await worker.starting.wait()
        result = asyncio.create_task(ask("hello"))
        await asyncio.sleep(0)
        assert not result.done()
        worker.proceed.set()
        assert await result == "olleh"
        return "stop"

    async with asyncio.timeout(1):
        assert await runtime.paired(worker, session) == "stop"
    assert worker.closed and worker.disposed


async def test_early_hangup_cancels_startup():
    worker = Worker()

    async def hangup(ask):
        await worker.starting.wait()
        return "stop"

    async with asyncio.timeout(1):
        assert await runtime.paired(worker, hangup) == "stop"
    assert worker.disposed


async def test_failed_worker_ends_link():
    class Bad(Worker):
        async def __aenter__(self):
            await self.proceed.wait()
            raise DeskError("not ready")

    worker = Bad()
    closed = asyncio.Event()

    async def session(ask):
        worker.proceed.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    with pytest.raises(DeskError, match="not ready"):
        async with asyncio.timeout(1):
            await runtime.paired(worker, session)
    assert closed.is_set()


async def test_cancel_during_startup_reaps_both_tasks():
    worker = Worker()
    active = asyncio.Event()
    closed = asyncio.Event()

    async def session(ask):
        try:
            active.set()
            await ask("hold")
        finally:
            closed.set()

    task = asyncio.create_task(runtime.paired(worker, session))
    await asyncio.wait_for(active.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert worker.disposed and closed.is_set()


def test_chained_hangup_and_output_gain(capsys, tmp_path):
    cli.emit("stopped")
    assert "hangup" in capsys.readouterr().out
    high = tmp_path / "high.toml"
    high.write_text("gain=0.51")
    with pytest.raises(DeskError):
        load_config(high)


def test_scoped_provider_key_is_explicit_and_owner_only(tmp_path, monkeypatch):
    from tools.trial import command

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    path = tmp_path / "key"
    path.write_text("NOT-A-LIVE-KEY\n")
    path.chmod(0o644)
    with pytest.raises(DeskError):
        cli.private_key(path)
    path.chmod(0o600)
    assert cli.private_key(path) == "NOT-A-LIVE-KEY"
    link = tmp_path / "other"
    link.symlink_to(path)
    with pytest.raises(DeskError):
        cli.private_key(link)
    args = command(1, "run", 90, False, None, path)
    assert "--elevenlabs-key-file" in args and "NOT-A-LIVE-KEY" not in str(args)
    with pytest.raises(DeskError):
        command(1, "wake-test", 30, False, None, path)


async def test_missing_eleven_key_rejected_before_audio(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr(cli, "hermes_python", lambda: "/usr/bin/python3")
    cfg = load_config(Path("examples/elevenlabs.toml"))
    cfg["elevenlabs_voice_id"] = "a" * 20
    with pytest.raises(DeskError, match="ELEVENLABS_API_KEY"):
        await cli.prepare("run", cfg)


@pytest.mark.parametrize(
    "key,value", [("HERMES_HOME", "/not-the-default"), ("HERMES_PROFILE", "separate")]
)
async def test_no_accidental_cross_profile_calls(key, value, monkeypatch):
    from desk.config import assert_default_profile

    monkeypatch.setenv(key, value)
    with pytest.raises(DeskError, match="default"):
        assert_default_profile()
    with pytest.raises(DeskError, match="default"):
        await cli.prepare("run", load_config())
    assert await cli.prepare("wake-test", load_config()) is None


async def test_missing_offline_cache_rejected_before_audio(monkeypatch):
    from desk import chained

    def unavailable(*a, **k):
        raise RuntimeError("private-cache")

    monkeypatch.setattr(cli, "hermes_python", lambda: "/usr/bin/python3")
    monkeypatch.setattr(chained, "_load_whisper", unavailable)
    with pytest.raises(DeskError, match="Whisper") as err:
        await cli.prepare("run", load_config(Path("examples/local.toml")))
    assert "private-cache" not in str(err.value)
