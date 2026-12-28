import asyncio
import json
from types import SimpleNamespace

import pytest
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from desk.config import load_config
from desk.contracts import SILENCE, DeskError
from desk.live import normal, replies, run_live, scrub_offer
from desk.live_worker import negotiate


def test_chunk_boundaries_and_dialect():
    text = "hello" * 99 + "🐛" * 140 + "—finished!"
    items = list(replies("item_2", text))
    assert len(items) > 2 and len({e["event_id"] for e in items}) == len(items)
    assert all(
        e["type"] == "delegation.context.append"
        and e["channel"] == "speakable"
        and e["delegation_item_id"] == "item_2"
        for e in items
    )
    assert all(0 < len(e["content"][0]["text"].encode()) <= 500 for e in items)
    assert "".join(e["content"][0]["text"] for e in items) == text
    assert normal("Hey, Hermes... Go To Sleep!") == "hey hermes go to sleep"


def test_hide_local_addresses_in_vendor_offer():
    sdp = (
        "v=0\r\nc=IN IP4 10.1.2.3\r\na=candidate:1 1 UDP 42 10.1.2.3 50000 typ host\r\n"
        "a=end-of-candidates\r\na=ice-ufrag:foo\r\n"
    )
    public = scrub_offer(sdp)
    assert "10.1.2.3" not in public and "a=ice-ufrag:foo" in public


class Native:
    kind, url = "subscription", "https://chatgpt.com/backend-api/codex"
    protocol = "frameless_bidi"
    calls = 0

    def gpt_live_status(self, voice):
        return {"auth": self.kind, "available": True}

    def voice_section(self):
        return {}

    def _chatgpt_sign_in(self, read_only):
        return SimpleNamespace(kind=self.kind, base_url=self.url)

    def _chatgpt_call(self, cred, sdp, history, timeout_s):
        self.calls += 1
        assert history is None and 0 < timeout_s <= 15
        return {"protocol": self.protocol, "transport": {"type": "webrtc", "sdp": "v=0"}}


@pytest.mark.parametrize(
    ("field", "bad"),
    [("kind", "api_key"), ("kind", "nous"), ("url", "https://example.com/backend-api/codex")],
)
def test_no_paid_or_untrusted_calls(field, bad):
    lib = Native()
    setattr(lib, field, bad)
    assert "error" in negotiate(lib, "v=0") and not lib.calls


def test_subscription_only():
    lib = Native()
    assert negotiate(lib, None) == {"ready": True} and not lib.calls
    assert negotiate(lib, "v=0") == {"answer": "v=0"} and lib.calls == 1
    lib.protocol = "live"
    assert "error" in negotiate(lib, "v=0")


class Mic:
    def __init__(self):
        self.drops = self.reads = self.writes = 0

    async def read(self):
        assert self.drops >= 1
        self.reads += 1
        await asyncio.sleep(0.02)
        return SILENCE

    async def write(self, frame, *, chirp=False):
        assert len(frame) == len(SILENCE)
        self.writes += 1

    async def flush(self):
        pass

    async def drain(self):
        pass

    async def discard_input(self):
        self.drops += 1


@pytest.mark.parametrize("mode", ["hangup", "idle", "cancel"])
async def test_bidirectional_webrtc(mode):
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    peer.addTrack(AudioStreamTrack())
    mic, events, answers, frames = Mic(), [], [], []
    canceled = asyncio.Event()
    channel = None

    async def offer(sdp):
        assert mic.reads == 0
        await peer.setRemoteDescription(RTCSessionDescription(type="offer", sdp=sdp))
        await peer.setLocalDescription(await peer.createAnswer())
        return peer.localDescription.sdp

    def send(typ, **item):
        channel.send(json.dumps({"type": typ, "item": item}))

    def stop():
        send("input_transcript.added", text="Go to")
        send("input_transcript.added", text=" sleep!")

    @peer.on("datachannel")
    def opened(dc):
        nonlocal channel
        channel = dc
        assert dc.label == "oai-events"

        @dc.on("message")
        def msg(raw):
            event = json.loads(raw)
            frames.append(event)
            if event["type"] == "delegation.context.append":
                stop()
            elif event["type"] == "session.close":
                send("session.closed")

    def emit(status):
        events.append(status)
        if status == "ready" and mode != "idle":
            send("input_transcript.added", text="Please stop calling it red.")
            for target in ("other", "client", "client"):
                send("delegation.created", type="delegation", target=target, id="one")

    async def ask(text):
        answers.append(text)
        if mode == "cancel":
            stop()
            try:
                await asyncio.Event().wait()
            finally:
                canceled.set()
        return "Blue."

    try:
        cfg = dict(load_config(), idle_seconds=1.2)
        async with asyncio.timeout(6):
            reason = await run_live(mic, ask, cfg, emit, exchange=offer)
        assert reason == ("idle" if mode == "idle" else "stop")
        assert mic.reads and mic.writes > 6 and events.count("ready") == 1
        assert frames[-1]["type"] == "session.close"
        if mode == "idle":
            assert not answers
        else:
            assert answers == ["Please stop calling it red."]
            assert canceled.is_set() == (mode == "cancel")
            assert set(events) <= {"ready", "thinking", "answered", "speaking"}
    finally:
        await peer.close()


async def test_bad_handshake_never_reads_mic():
    mic = Mic()

    async def offer(sdp):
        raise RuntimeError("sensitive detail")

    with pytest.raises(DeskError) as exc:
        await run_live(mic, None, load_config(), lambda status: None, exchange=offer)
    assert not mic.reads and "sensitive" not in str(exc.value)
