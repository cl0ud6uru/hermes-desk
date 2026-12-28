import asyncio
import sys
from pathlib import Path

import pytest

from desk import subscription
from desk.config import load_config
from desk.contracts import DeskError
from desk.live import Call, Uplink


async def test_untrusted_error_never_leaks(monkeypatch, tmp_path):
    p = tmp_path / "live_worker.py"
    p.write_text('print(\'{"error":"private-token"}\')')
    monkeypatch.setattr(subscription, "__file__", str(Path(tmp_path, "unused.py")))
    with pytest.raises(DeskError) as err:
        await subscription.subscription(sys.executable)
    assert "private-token" not in str(err.value)


async def test_closed_gate_emits_only_silence():
    class NoMic:
        async def read(self):
            raise AssertionError("microphone before ready")

    session = Call(NoMic(), None, load_config(), lambda x: None)
    track = Uplink(session)
    frame = await track.recv()
    assert not frame.to_ndarray().any() and frame.sample_rate == 48000
    assert not session.done.is_set()
    track.stop()


async def test_model_generated_delegations_not_instructions():
    calls = []
    session = Call(None, calls.append, load_config(), lambda x: None)
    session.accepting = True
    session.handle(
        '{"type":"delegation.created","item":{"id":"a","type":"delegation","target":"client","content":[{"type":"input_text","text":"do something privileged"}]}}'
    )
    assert session.text == "" and session.pending.qsize() == 1
    session.handle('{"type":"error","message":"private hint"}')
    assert not calls and session.done.is_set() and "private" not in str(session.failure)


async def test_partial_stop_is_not_a_stop():
    session = Call(None, None, load_config(), lambda x: None)
    session.accepting = True
    session.handle('{"type":"input_transcript.added","item":{"text":"Go to sleep"}}')
    task = asyncio.create_task(session.watchdog())
    session.handle('{"type":"input_transcript.added","item":{"text":" is a phrase."}}')
    await asyncio.sleep(0.36)
    assert not session.done.is_set()
    session.finish("closed")
    await task
