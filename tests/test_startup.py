"""Full mode: local cue and bounded post-cue audio, with no real devices or accounts."""

import asyncio
import json

import numpy as np
import pytest
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from desk import live
from desk.config import load_config
from desk.contracts import SAMPLES, SILENCE, DeskError


async def test_full_standby_preloads_local_assets_without_negotiating(monkeypatch):
    from unittest.mock import AsyncMock

    from desk import __main__ as cli
    from desk.sound import chirp_pcm

    check = AsyncMock()
    monkeypatch.setattr(cli, "subscription", check)
    monkeypatch.setattr(cli, "assert_default_profile", lambda: None)
    monkeypatch.setattr(cli, "hermes_python", lambda: "installed")
    chirp_pcm.cache_clear()
    await cli.prepare("standby", dict(load_config(), full=True))
    check.assert_awaited_once_with("installed")
    assert chirp_pcm.cache_info().currsize == 2
    assert cli.preload_live()[1] is live.run_live
    assert chirp_pcm.cache_info().misses == 2


class Source:
    def __init__(self):
        self.events = []
        self.reads = 0
        self.speech_done = asyncio.Event()
        self.readers = set()

    async def read(self):
        assert self.events[:3] == ["drain", "discard", "listening"]
        self.readers.add(asyncio.current_task())
        self.reads += 1
        if self.reads <= 10:
            # Only voiced before negotiation succeeds. Never replayed by the source.
            wave = np.sin(np.arange(SAMPLES) * 2 * np.pi / 48) * 5000
            return wave.astype("<i2").tobytes()
        self.speech_done.set()
        return SILENCE

    async def write(self, frame, *, chirp=False):
        if chirp:
            assert not self.events

    async def drain(self):
        self.events.append("drain")

    async def discard_input(self):
        self.events.append("discard")

    async def flush(self):
        pass

    def call(self):
        return live.Call(self, None, dict(load_config(), full=True), self.events.append)


async def test_only_post_cue_audio_reaches_a_delayed_webrtc_peer():
    mic = Source()
    call = mic.call()
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    peer.addTrack(AudioStreamTrack())
    received = asyncio.Event()

    @peer.on("datachannel")
    def opened(dc):
        @dc.on("message")
        def close(msg):
            if json.loads(msg)["type"] == "session.close":
                dc.send(json.dumps({"type": "session.closed"}))

    async def offer(sdp):
        assert mic.events == ["drain", "discard", "listening"]
        await mic.speech_done.wait()
        assert not call.accepting
        await peer.setRemoteDescription(RTCSessionDescription(type="offer", sdp=sdp))
        await peer.setLocalDescription(await peer.createAnswer())
        return peer.localDescription.sdp

    async def listen():
        await call.connected.wait()
        track = peer.getReceivers()[0].track
        while True:
            samples = (await track.recv()).to_ndarray()
            if np.max(np.abs(samples)) > 500:
                received.set()
                call.finish("stop")
                return

    task = asyncio.create_task(listen())
    try:
        async with asyncio.timeout(5):
            assert await call.run(offer) == "stop"
            await task
        assert received.is_set() and mic.events.count("ready") == 1
        assert len(mic.readers) == 1 and all(t.done() for t in mic.readers)
        assert call.capture is None and not call.accepting
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await peer.close()


async def test_buffer_is_ordered_and_no_audio_leaks_through_closed_gate(monkeypatch):
    mic = Source()
    call = mic.call()
    blocks = iter(i.to_bytes(2, "little") * SAMPLES for i in range(1, 100))

    async def read():
        return next(blocks)

    mic.read = read

    async def link(exchange):
        track = live.Uplink(call)
        while len(call.capture) < 5:
            await asyncio.sleep(0.005)
        assert not (await track.recv()).to_ndarray().any()
        call.accepting = True
        for i in range(1, 7):
            frame = await track.recv()
            assert frame.pts == i * SAMPLES
            assert (frame.to_ndarray() == i).all()
        call.finish("stop")
        assert not (await track.recv()).to_ndarray().any()
        return call.reason

    monkeypatch.setattr(call, "_session", link)
    async with asyncio.timeout(2):
        assert await call.run(None) == "stop"
    assert call.capture is None


@pytest.mark.parametrize("case", ["cancel", "failed", "overflow", "broken"])
async def test_failed_link_drops_early_audio_and_reaps_reader(case, monkeypatch):
    mic = Source()
    call = mic.call()
    started = asyncio.Event()
    if case == "overflow":
        monkeypatch.setattr(live, "MAX_CAPTURE_FRAMES", 2)
    if case == "broken":

        async def bad():
            raise RuntimeError("private mic details")

        mic.read = bad

    async def offer(sdp):
        started.set()
        if case == "failed":
            await mic.speech_done.wait()
            raise ValueError("private remote details")
        await asyncio.Event().wait()

    async with asyncio.timeout(2):
        task = asyncio.create_task(call.run(offer))
        if case == "cancel":
            await started.wait()
            await mic.speech_done.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(DeskError) as err:
                await task
            assert "private" not in str(err.value)
    assert "ready" not in mic.events and not call.accepting
    assert call.capture is None and all(t.done() for t in mic.readers)
    assert mic.events.count("listening") == 1
